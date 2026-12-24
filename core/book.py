import pandas as pd
from collections import deque

class Book():
    bids: dict[int, float]
    asks: dict[int, float]
    last_ts: pd.Timestamp
    history: deque

    def __init__(self):
        self.bids = {}
        self.asks = {}
        self.last_ts = pd.NaT
        self.history = deque(maxlen=10)

    def apply(self, side, tick, size, src_ts=None):
        if side == "bid":
            side_dict = self.bids
        elif side == "ask":
            side_dict = self.asks
        else:
            raise ValueError(side)

        old_size = side_dict.get(int(tick))
        self.history.append({
            "src_ts": src_ts,
            "side": side,
            "tick": tick,
            "old_size": old_size
        })

        if size == 0:
            side_dict.pop(int(tick), None)
            return

        side_dict[int(tick)] = size

    def load(self, bid_tick, bid_size, ask_tick, ask_size):
        self.bids = dict(zip(map(int, bid_tick), bid_size))
        self.asks = dict(zip(map(int, ask_tick), ask_size))
        self.history.clear()

    def to_lists(self):
        bid_tick = []
        bid_size = []
        ask_tick = []
        ask_size = []

        if len(self.bids) != 0: 
            bid_tick, bid_size = zip(*sorted(self.bids.items(), reverse=True))
        if len(self.asks) != 0:
            ask_tick, ask_size = zip(*sorted(self.asks.items(), reverse=False))

        return list(bid_tick), list(bid_size), list(ask_tick), list(ask_size)

    # bid_tick, bid_size, ask_tick, ask_size = self.to_lists()
    def matches(self, gBid_tick, gBid_size, gAsk_tick, gAsk_size):
        gBids = dict(zip(gBid_tick, gBid_size))
        gAsks = dict(zip(gAsk_tick, gAsk_size))

        return (
            self.bids == gBids and
            self.asks == gAsks
        )

    def diff(self, gBid_tick, gBid_size, gAsk_tick, gAsk_size):
        b, a = self.bids, self.asks

        gB = dict(zip(gBid_tick, gBid_size))
        gA = dict(zip(gAsk_tick, gAsk_size))
        
        bid_levels = gB.keys() | b.keys()
        ask_levels = gA.keys() | a.keys()

        n_bid_diff = sum(b.get(l) != gB.get(l) for l in bid_levels)
        n_asks_diff = sum(a.get(l) != gA.get(l) for l in ask_levels)

        gB_top_tick = max(gB) if gB else None
        gA_top_tick = min(gA) if gA else None
        b_top_tick  = max(b)  if b else None
        a_top_tick  = min(a)  if a else None

        gB_top = (gB_top_tick, gB[gB_top_tick]) if gB else None
        gA_top = (gA_top_tick, gA[gA_top_tick]) if gA else None
        b_top =  (b_top_tick,   b[b_top_tick ]) if b else None
        a_top =  (a_top_tick,   a[a_top_tick ]) if a else None

        if gB_top == b_top and gA_top == a_top:
            top_diff = False
        else:
            top_diff = True

        return n_bid_diff, n_asks_diff, top_diff

    def matches_before(self, bid_tick, bid_size, ask_tick, ask_size, snap_src_ts):
        hist = self.history

        bids_copy = dict(self.bids)
        asks_copy = dict(self.asks)

        gBids = dict(zip(map(int, bid_tick), bid_size))
        gAsks = dict(zip(map(int, ask_tick), ask_size))

        for change in reversed(hist):
            src_ts, side, tick, old_size = change.values()
            
            if src_ts is None or src_ts < snap_src_ts:
                break

            if side == "bid":
                side_dict = bids_copy
            elif side == "ask":
                side_dict = asks_copy
            else:
                raise ValueError(side)

            if old_size is None:
                side_dict.pop(int(tick), None)
            else:
                side_dict[int(tick)] = old_size


            if (
                bids_copy == gBids and
                asks_copy == gAsks
            ): return True

        return False


            
        

if __name__ == "__main__":
    b = Book()
    assert b.to_lists() == ([], [], [], [])
    b.apply("bid", 450, 10.0); b.apply("bid", 470, 5.0); b.apply("ask", 520, 3.0)
    assert b.to_lists() == ([470, 450], [5.0, 10.0], [520], [3.0])
    b.apply("bid", 470, 7.0)            # overwrite, not add
    b.apply("bid", 450, 0.0)            # delete
    b.apply("ask", 999, 0.0)            # delete a level that isn't there: no error
    assert b.to_lists() == ([470], [7.0], [520], [3.0])
    b.load([600, 590], [1.0, 2.0], [], [])
    assert b.to_lists() == ([600, 590], [1.0, 2.0], [], [])
    assert b.matches([600, 590], [1.0, 2.0], [], [])
    assert not b.matches([600, 590], [1.0, 2.5], [], [])
    assert not b.matches([600], [1.0], [], [])
    import numpy as np                  # snapshot lists arrive as numpy arrays from parquet
    assert b.matches(np.array([600, 590], dtype="int16"), np.array([1.0, 2.0]), np.array([], dtype="int16"), np.array([]))
    print("standard book tests pass")

    T = lambda ms: pd.Timestamp("2026-01-01") + pd.Timedelta(milliseconds=ms)
    b = Book(); b.load([500], [10.0], [600], [5.0])
    b.apply("ask", 610, 3.0, src_ts=T(2))                       # new ask, 1 ms after the snapshot below
    assert not b.matches([500], [10.0], [600], [5.0])
    assert b.matches_before([500], [10.0], [600], [5.0], T(1))   # undo the 610 ask -> matches
    assert not b.matches_before([500], [10.0], [600], [5.0], T(3))  # change is older than snapshot: don't undo
    b.apply("bid", 500, 7.0, src_ts=T(4))                        # overwrite an existing level
    assert b.matches_before([500], [10.0], [600], [5.0], T(1))   # needs both undone; 500 goes back to 10.0
    assert b.to_lists() == ([500], [7.0], [600, 610], [5.0, 3.0])   # the real book is untouched
    assert b.matches_before([500], [10.0], [600], [5.0], T(2))   # same-ms change counts (>=)
    b.load([1], [1.0], [], [])
    assert not b.matches_before([500], [10.0], [600], [5.0], T(0))  # load cleared history
    print("stale tests pass")
