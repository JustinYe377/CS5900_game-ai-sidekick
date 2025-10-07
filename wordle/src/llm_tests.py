import time
import wandb
from classes.GameState import GameState, Status
from classes.LetterCell import Feedback
from constants import LLM_MODEL, LLM_PLATFORM, MAX_LLM_CONTINUOUS_CALLS

NUM_RUNS = 10

# Free-tier safety: adjust these values as needed
CLOUD_REQUEST_DELAY = 60  # seconds between runs for Gemini/OpenAI
LOCAL_REQUEST_DELAY = 0   # no delay for Ollama


def run_game(game: GameState, run_id: int, total_tries: int, total_success: int):
    """Run a single Wordle game using the configured LLM backend."""
    print(f"\n=== Starting run {run_id + 1} ({LLM_PLATFORM}:{LLM_MODEL}) ===")
    game.reset()
    total_completion = 0

    while game.status != Status.end:
        try:
            game.enter_word_from_ai()
        except Exception as e:
            print(f"[ERROR] LLM call failed: {e}")
            break

        # get feedback
        offset = 0 if game.status == Status.end else 1
        feedback = game.words[game.current_word_index - offset].get_feedback()

        # check completion
        completion = sum(
            0 if fdb == Feedback.incorrect else
            0.5 if fdb == Feedback.present else
            1 for fdb in feedback
        )

        if game.was_valid_guess:
            total_completion += completion

    avg_game_completion = total_completion / game.num_of_tries()
    total_success += 1 if game.success else 0
    total_tries += game.num_of_tries()

    print(f"Average completion: {avg_game_completion:.2f} / 5")
    print(f"Avg tries so far: {total_tries / (run_id + 1):.2f}")
    print(f"Success rate: {total_success / (run_id + 1):.2f}")
    print("-" * 40)

    wandb.log(
        {
            "average_game_completion": avg_game_completion,
            "rolling_avg_tries": total_tries / (run_id + 1),
            "rolling_avg_success": total_success / (run_id + 1)
        },
        step=(run_id + 1)
    )

    return total_tries, total_success


def test_games():
    """Run multiple test games and throttle if using cloud API."""
    game = GameState(show_window=False, logging=False)
    total_success = 0
    total_tries = 0

    print(f"\n[INFO] Running tests using {LLM_PLATFORM.upper()} model: {LLM_MODEL}")
    print("[INFO] Cloud LLMs have cooldown limits; local LLMs run continuously.\n")

    for i in range(NUM_RUNS):
        total_tries, total_success = run_game(game, i, total_tries, total_success)

        # Apply cooldown based on platform type
        if i < NUM_RUNS - 1:
            if LLM_PLATFORM.lower() in ["gemini", "openai"]:
                print(f"[WAIT] Cooling down {CLOUD_REQUEST_DELAY}s to respect API limits...\n")
                time.sleep(CLOUD_REQUEST_DELAY)
            else:
                # Local (Ollama) can go immediately
                time.sleep(LOCAL_REQUEST_DELAY)


if __name__ == "__main__":
    wandb.init(
        project="llm-wordle",
        name=f"{LLM_MODEL}-{MAX_LLM_CONTINUOUS_CALLS}-retries"
    )
    test_games()
