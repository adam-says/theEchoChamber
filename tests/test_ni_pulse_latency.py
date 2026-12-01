import numpy as np

from tools.ni_pulse_latency import edges, pair_delays


def test_pairs_each_firing_with_the_next_edge_only_within_the_window():
    x = np.zeros(3000)
    x[1100:1200] = 1.0   # answers the firing at 1000
    x[2600:2700] = 1.0   # too late for the firing at 2000 with a 500-sample window
    up = edges(x, 0.5)
    assert up.tolist() == [1100, 2600]
    assert edges(x, 0.5, rising=False).tolist() == [1200, 2700]
    gaps = pair_delays(up, np.array([1000, 2000]), window=500)
    assert gaps[0] == 100 and np.isnan(gaps[1])
