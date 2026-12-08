import pytest
from bos_coster import solve as solve_bos_coster
from calculator import InvalidProgramError, run_program, score_program
from pool_greedy import solve as solve_pool_greedy
from puzzles import PATH_PRACTICE_PUZZLES, Puzzle, load_puzzles

EXAMPLE = Puzzle(puzzle_id="example_0001", starting_values=(3,), targets=(1, 2, 5, 8), value_limit=9)
EXAMPLE_PROGRAM = [("/", 0, 0, 1), ("-", 0, 1, 2), ("+", 0, 2, 3), ("+", 0, 3, 4)]


def test_worked_example_scores_four():
    assert score_program(EXAMPLE, EXAMPLE_PROGRAM) == 4


def test_destination_may_be_a_source():
    puzzle = Puzzle(puzzle_id="double", starting_values=(3,), targets=(12,), value_limit=12)
    assert score_program(puzzle, [("+", 0, 0, 0), ("+", 0, 0, 0)]) == 2


def test_target_stays_covered_after_overwrite():
    puzzle = Puzzle(puzzle_id="overwrite", starting_values=(3,), targets=(6,), value_limit=12)
    assert score_program(puzzle, [("+", 0, 0, 1), ("+", 1, 1, 1)]) == 2


@pytest.mark.parametrize(
    ("program", "message"),
    [
        ([("-", 0, 0, 1)], "illegal"),
        ([("/", 0, 1, 2)], "undefined"),
        ([("+", 0, 0, 1), ("/", 0, 1, 2)], "illegal"),
        ([("+", 0, 0, 1), ("*", 0, 1, 2)], "exceeds value_limit"),
        ([("+", 0, 0, 48)], "out of range"),
        ([("%", 0, 0, 1)], "unknown operator"),
        ([("/", 0, 0, 1)], "targets never produced"),
    ],
)
def test_illegal_programs_are_rejected(program, message):
    with pytest.raises(InvalidProgramError, match=message):
        run_program(EXAMPLE, program)


def test_bos_coster_solves_example_validly():
    assert score_program(EXAMPLE, solve_bos_coster(EXAMPLE)) >= EXAMPLE.lower_bound


def test_pool_greedy_programs_are_valid_on_small_practice_puzzles():
    puzzles = [puzzle for puzzle in load_puzzles(PATH_PRACTICE_PUZZLES) if puzzle.design_tier != "hard"]
    for puzzle in puzzles:
        assert score_program(puzzle, solve_pool_greedy(puzzle)) >= puzzle.lower_bound
