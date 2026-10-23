"""Paired, role-independent arena using exactly the official Level 4 search."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'level-3'))
from colony_one import ColonyOneEnv,mcts
from colony_one.baselines import GreedyAgent
from colony_one.onnx_runner import OnnxEvaluator
_models={}
def model(path):
    if path not in _models:_models[path]=OnnxEvaluator(path)
    return _models[path]
def match(task):
    candidate,opponent,seed,side=task
    other='MAGENTA' if side=='CYAN' else 'CYAN'
    rng={side:np.random.default_rng(np.random.SeedSequence([seed,0,2026])),other:np.random.default_rng(np.random.SeedSequence([seed,1,2026]))}
    agents={side:model(candidate),other:GreedyAgent() if opponent=='greedy' else model(opponent)}
    if opponent=='greedy':agents[other].rng=rng[other]
    opening=[]
    env=ColonyOneEnv(seed=seed);config=mcts.MCTSConfig(simulations=100)
    while not env.terminated:
        agent=agents[env.current_team]
        if isinstance(agent,GreedyAgent):a=agent.select(env.board,env.current_team,env.actions_left,env.round_number)
        else:a=mcts.search_action(env.board,env.current_team,env.actions_left,env.round_number,agent,config,rng=rng[env.current_team])
        assert a is not None
        if env.action<=8:opening.append(env.current_team+":"+env.format_action(a))
        env.step(a)
    return {'seed':seed,'side':side,'win':env.winner==side,'actions':env.action-1,'opening':hashlib.sha256('|'.join(opening).encode()).hexdigest()}
def arena(candidate,opponent,pairs,seed,workers=4):
    tasks=[(str(candidate),str(opponent),seed+i,side) for i in range(pairs) for side in ('CYAN','MAGENTA')]
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(match,tasks))
    return {'wins':sum(r['win'] for r in rows),'games':len(rows),'rate':sum(r['win'] for r in rows)/len(rows),
        'sides':{s:{'wins':sum(r['win'] for r in rows if r['side']==s),'games':pairs} for s in ('CYAN','MAGENTA')},'results':rows}
