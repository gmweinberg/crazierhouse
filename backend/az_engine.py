
import json
import subprocess


class AlphaZeroEngine:
    def __init__(self, executable, game_string, model_path,
                 checkpoint=0, simulations=100, uct_c=2.0, show_child=False):
        self.process = subprocess.Popen(
            [
                executable,
                f"--game={game_string}",
                f"--az_path={model_path}",
                f"--az_checkpoint={checkpoint}",
                f"--max_simulations={simulations}",
                f"--uct_c={uct_c}",
                f"--show_child={str(show_child).lower()}",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )

    def evaluate(self, position=None):
        if self.process.poll() is not None:
            raise RuntimeError("AlphaZero engine has exited")

        self.process.stdin.write((position or "") + "\n")
        self.process.stdin.flush()

        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("No response from AlphaZero engine")

        result = json.loads(response)
        if "error" in result:
            raise RuntimeError(result["error"])

        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait()

