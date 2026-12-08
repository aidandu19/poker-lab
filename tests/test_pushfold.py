from pokerlab.cards import class_name
from pokerlab.solver.pushfold import PushFoldGame


def test_pushfold_converges_and_looks_right():
    sol = PushFoldGame(10).solve(iterations=800)
    names = {class_name(i): i for i in range(169)}
    assert sol.exploitability_mbb < 2.0          # under 0.002 bb/hand
    assert sol.curve[0][1] > 20 * sol.curve[-1][1]
    assert sol.shove[names["AA"]] > 0.99 and sol.shove[names["K2s"]] > 0.99
    assert sol.shove[names["72o"]] < 0.01
    assert sol.call[names["A2o"]] > 0.99 and sol.call[names["T7o"]] < 0.01
    # known result: at 10bb the SB shoves roughly 55-60% of hands
    g = PushFoldGame(10)
    share = (sol.shove * g.wi).sum() / g.wi.sum()
    assert 0.5 < share < 0.65


def test_tiny_stack_shoves_almost_everything():
    sol = PushFoldGame(1.5).solve(iterations=400)
    g = PushFoldGame(1.5)
    share = (sol.shove * g.wi).sum() / g.wi.sum()
    assert share > 0.9
