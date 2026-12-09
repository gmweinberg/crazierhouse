import os
import pyspiel
from util import terminal_payload
from az_engine import AlphaZeroEngine


class AZBot:
    def __init__(self, game, initial_board):
        self.game = game
        self.az_engine = AlphaZeroEngine(
            executable="/home/gweinberg/open_spiel/build/algorithms/alpha_zero_torch/alpha_zero_torch_server",
            game_string=str(game),
            model_path=os.path.expanduser(
                "~/az_runs/checkers/d8w64/"
            ),
            checkpoint=850,
            simulations=800,
            uct_c=8
        )
        self.initial_board = initial_board
        self.step_results = {}


    def step(self, state):
        request = (
            self.initial_board
            + "|"
            + ",".join(map(str, state.history()))
        )
        self.step_results = self.az_engine.evaluate(request)
        print('step request', request)
        return self.step_results["action"]

    def get_evaluation(self):
        return self.step_results

class Checkers:
    def __init__(self):
        self.game_name = "checkers"
        self.game_parame = None
        self.game = None
        self.state = None
        self.position = None
        self.initial_board = None

    def get_initial_state(self, data):
        params = {}
        params['columns'] = data.get("columns", 8)
        params['rows'] = data.get("rows", 8)
        params['three_move_ballot'] = data.get("three_move_ballot", False)
        fen = data.get("fen")
        self.game_params = params
        self.game = pyspiel.load_game(self.game_name, params)
        if fen:
            self.state = self.game.new_initial_state(fen)
        else:
            self.state = self.game.new_initial_state()
        self.initial_board = self.state.to_custom_board()
        return self.state

    def get_state_data(self, last_action):
        statestr = self.state.to_custom_board()
        result = {}
        result['type'] = 'state'
        result['pom'] = statestr[0]
        result['board'] = statestr
        result['no_progress'] = self.state.get_moves_without_progress()

        if last_action is not None:
            print("last_action", last_action)
            result['last_move'] = self.state.action_to_string(last_action)
        else:
            result['last_move'] = None
        if self.state.is_terminal():
            result.update(terminal_payload(self.state))
        return result

    def apply_player_move(self, data):
        print(data)
        move = data['move']
        action = self.state.to_action(move)
        legal = self.state.legal_actions()
        if action in legal:
            self.state.apply_action(action)
            return True, action
        else:
            print("attempy to apply illegal move", move)

        return False, None

    def undo_last_action(self):
        last = self.state.full_history()[-1]
        self.state.undo_action(last.player, last.action)

    def get_mcts_bot(self):
        bot  = AZBot(game=self.game, initial_board=self.initial_board)
        return bot

    def handle_command(self, data):
        cmd = data['cmd']
        return {}, False
