import os
import pyspiel
import torch
import numpy as np
from util import terminal_payload
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from az_engine import AlphaZeroEngine
#from gomoku9_net import GomokuNet as Gomoku9Net
#from gomoku_mcts import MCTS

#class MCTSBot:
#    def __init__(self, game, net):
#        self.game = game
#        self.net = net
#        self.mcts = MCTS(game, net, DEVICE)

#    def step(self, state):
#        pi = self.mcts.run(state)
#        return np.argmax(pi)

#    def value(self, state):
#        return self.mcts.value(state)


class AZBot:
    def __init__(self, game, initial_board):
        self.game = game
        self.az_engine = AlphaZeroEngine(
            executable="/home/gweinberg/open_spiel/build/algorithms/alpha_zero_torch/alpha_zero_torch_server",
            game_string=str(game),
            model_path=os.path.expanduser(
                "~/az_runs/gomoku9/d8w64/"
            ),
            checkpoint=-1,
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


class Gomoku:
    def __init__(self):
        self.game_name = "gomoku"
        self.game = None
        self.game_params = None
        self.state = None
        self.dims = None
        self.size = None
        self.connect = None
        self.wrap = None

    def get_initial_state(self, data):
        params = {}
        params['size'] = data.get("size", 15)
        params['connect'] = data.get("connect", 5)
        params['dims'] = data.get("dims", 2)
        params['wrap'] =  data.get("wrap", False)
        self.game_params = params
        self.game = pyspiel.load_game(self.game_name, params)
        fen = data.get("fen")
        if fen:
            self.state = self.game.new_initial_state(fen)
        else:
            self.state = self.game.new_initial_state()
        #self.initial_board = str(state)[1:]
        statestr = str(self.state)
        self.initial_board = statestr.replace("\n", "") 
        return self.state

    def get_state_data(self, last_action):
        state = self.state
        statestr = str(state)
        result = {}
        result['type'] = 'state'
        result['pom'] = 'black' if statestr[0] == 'B' else 'white'
        result['board'] = statestr.replace("\n", "")

        if last_action is not None:
            print("last_action", last_action)
            result['last_move'] = self.game.action_to_move(last_action)
        else:
            result['last_move'] = None
        if state.is_terminal():
            result.update(terminal_payload(state))
        return result

    def apply_player_move(self, data):
        print(data)
        coord = data['coord']
        action = self.game.move_to_action(coord=coord)
        legal = self.state.legal_actions()
        if action in legal:
            self.state.apply_action(action)
            return True, action
        else:
            print("Illegal move")

        return False, None

    def get_mcts_bot(self):
        bot  = AZBot(game=self.game, initial_board=self.initial_board)
        return bot

    def get_mcts_bot_old(self):
        pt_name = None
        if self.game_params['size'] == 9:
            net = Gomoku9Net().to(DEVICE)
            pt_name = 'gomoku_9.pt'
            checkpoint = torch.load(pt_name, map_location=DEVICE)
            net.load_state_dict(checkpoint['model_state_dict'])
            bot = MCTSBot(self.game, net)
            return bot

    def handle_command(self, data):
        cmd = data['cmd']
        return {}, False

