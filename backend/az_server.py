from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import asyncio
import math
import random
import time
import pyspiel

import torch
from train_value_policy import PVNet  # or wherever you defined it
import numpy as np
import torch.nn.functional as F
#from min_mcts import get_mcts_stuff
from crazyhouse import Crazyhouse
from gomoku import Gomoku
from shogi import Shogi
from checkers import Checkers

app = FastAPI()

#mcts_stuff = get_mcts_stuff()
#mcts_bot = mcts_stuff['mcts_bot']
#model = mcts_stuff['model']

class FakeBot:
    def step(self, state):
        pass
    def get_evaluation(self):
        return [0, 0]


def get_evaluation(state, mcts_bot):
    """Return evaluation from player zero's point of view.
       Note that for chess player 0 is black."""
    if state.is_terminal():
        return {
            "raw_value": state.returns()[0],
            "search_value": state.returns()[0],
        }

    if state.is_chance_node():
        return None
    if mcts_bot:
        mcts_bot.step(state)
        return mcts_bot.get_evaluation()


def apply_random_move(state):
    legal_actions = state.legal_actions()
    if legal_actions:
        random_action = random.choice(legal_actions)
        state.apply_action(random_action)
        #uci = state.action_to_string(random_action)
        #return uci
        return random_action

def apply_mcts_move(state, bot):
    #print("MCTS MOVE for player:", state.current_player())
    ai_action = bot.step(state)
    if ai_action is None:
        return
    if ai_action not in state.legal_actions():
        print("ILLEGAL ACTION:", ai_action)
        print("LEGAL:", state.legal_actions())
        raise RuntimeError("Illegal MCTS action")
    if True:
        print("evaluation",  bot.get_evaluation())
    state.apply_action(ai_action)
    return ai_action


def maybe_bot_move(state, players, bot):
    if state.is_chance_node():
        outcomes = state.chance_outcomes()
        actions, probs = zip(*outcomes)
        action = random.choices(actions, probs)[0]
        state.apply_action(action)
        return action

    cp = state.current_player()
    if cp < 0 or cp >= len(players.players):
        return
    if players.players[cp] == 'human':
        return
    if players.players[cp] == 'bot':
        last_action = apply_mcts_move(state, bot)
    elif players.players[cp] == 'random':
        last_action = apply_random_move(state)
    else:
        raise Exception('maybe_bot_move wtf???')
    return last_action

def get_server_class(game_name):
    if game_name == "checkers":
        return Checkers()
    if game_name == "crazyhouse":
        return Crazyhouse()
    if game_name == "gomoku":
        return Gomoku()
    if game_name == "shogi":
        return Shogi()
    raise Exception("Invalid game name")

def check_mate(state):
    mi1 = False
    for action in state.legal_actions():
        child = state.clone()
        child.apply_action(action)
        if child.is_terminal():
            mi1 = True
            print("Mate in one:", state.action_to_string(action), action)

class Endpoint():
    def __init__(self, ws):
        self.ws = ws
        self.game = None
        self.state = None
        self.players = None
        self.mcts_bot = None
        self.paused = False

    async def new_game(self, data):
        self.server_class = get_server_class(data['game'])
        self.state = self.server_class.get_initial_state(data)
        state = self.state
        print("state", state)
        print("FEN:", str(state))
        print("History:", state.history())
        print("Current player:", state.current_player())
        self.players = Players(data)
        # always get a bot, we need it for evaluation
        mcts_bot = self.server_class.get_mcts_bot()
        if mcts_bot is None:
            mcts_bot = FakeBot()
        self.mcts_bot = mcts_bot

        # Send initial board
        initial_data = self.server_class.get_state_data(None)
        initial_data["evaluation"] = get_evaluation(state, mcts_bot)
        print("initial data", initial_data)
        await self.ws.send_json(initial_data)

    async def do_inhuman_moves(self):
        """Do all moves by bots, random players, and chance players."""
        while True:
            if self.paused:
                break
            last_action = maybe_bot_move(self.state, self.players, self.mcts_bot)
            if last_action is not None:
                move_data =  self.server_class.get_state_data(last_action)
                print("sending", move_data)
                await self.ws.send_json(move_data)
                await asyncio.sleep(0.5)
            else:
                break

    async def do_human_move(self, data):
        state = self.state
        server_class = self.server_class
        self.paused = False
        if state is not None:
            if self.players.human_on_move(state):
                applied, last_action =  server_class.apply_player_move(data)
                if applied:
                    move_data = server_class.get_state_data(last_action)
                    move_data["evaluation"] = get_evaluation(state, self.mcts_bot)
                    print("sending", move_data)
                    await self.ws.send_json(move_data)
                    await self.do_inhuman_moves()

    def pause(self):
        self.paused = True

    async def undo(self):
        self.server_class.undo_last_action()
        undo_data = self.server_class.get_state_data(None)
        print('undo_data', undo_data)
        await self.ws.send_json(undo_data)

    async def unpause(self):
        self.paused = False
        await self.do_inhuman_moves()

    def handle_misc(self, data):
        return self.server_class.handle_command(data)
                
# ------------------ await ws.send_json(data)----------------------------------
# WebSocket endpointstate
# ----------------------------------------------------
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    endpoint = None
    try:
        while True:
            handled = False
            data = await ws.receive_json()
            print('data', data)
            cmd = data.get("cmd")
            print("cmd", cmd)

            # ----------------------------------------
            #                NEW GAME
            # ----------------------------------------
            if cmd == "newgame":
                endpoint = Endpoint(ws)
                await endpoint.new_game(data)
                handled = True
                await endpoint.do_inhuman_moves()
                #side = data.get("side", "white")

            # ----------------------------------------
            #                PLAYER MOVE
            # ----------------------------------------
            if cmd == "move":
                handled = True
                await endpoint.do_human_move(data)
            elif cmd == "pause": # this does not yet work
                handled = True
                endpoint.pause()
            elif cmd == "unpause":
                handled = True
                await endpoint.unpause()
            elif cmd == "undo":
                handled = True
                await endpoint.undo()

            if not handled:
                result, handled = endpoint.handle_msc(data)
                if result:
                    await ws.send_json(result)

            if not handled:
                print("unknown command", data)
    except WebSocketDisconnect:
        return


class Players:
    def __init__(self, data):
        self.players = [data.get("player0", "human"), data.get("player1", "bot")]

    def all_bots(self):
        return all(p in ('bot', 'random') for p in self.players)

    def any_mcts_bots(self):
        return 'bot' in self.players

    def human_on_move(self, state):
        p = state.current_player()
        return 0 <= p < len(self.players) and self.players[p] == 'human'


async def playBotGame(ws, state, players, server_class):
    print('players:', players[0], players[1])
    while True:
        last_action = None
        if state.is_terminal():
            break
        check_mate(state)
        last_action = maybe_bot_move()
        if last_action:
            move_data = server_class.get_state_data(last_action)
            await ws.send_json(move_data)
            await asyncio.sleep(1)
