"""Continue DQN training from the baseline checkpoint with Double-DQN targets,
Huber loss and a slower epsilon schedule. Saves the best policy on a validation
set of CartPole seeds; the evaluator only decodes greedy actions from the network.
"""
import copy
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

import dataset
from student import DQN

torch.set_num_threads(2)
SEED = 20261217
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cpu")
GAMMA = 0.99
BATCH = 128
LR = 5e-4
MEM = 100000
TRAIN_EPISODES = 700
VAL_SEEDS = list(range(1000, 1050))
WARM_START = 100

policy = DQN(4, 2).to(device)
policy.load_state_dict(torch.load("results/dqn_model.pth", map_location="cpu", weights_only=True))
target = copy.deepcopy(policy).eval()
opt = torch.optim.Adam(policy.parameters(), lr=LR)
buf = deque(maxlen=MEM)
rng = np.random.default_rng(SEED)
env = dataset.create_env()


@torch.no_grad()
def greedy_action(state):
    return int(policy(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)).argmax(1).item())


@torch.no_grad()
def evaluate(seeds):
    policy.eval()
    rewards = []
    for seed in seeds:
        state, _ = env.reset(seed=int(seed))
        done = False
        total = 0.0
        while not done:
            action = greedy_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
        rewards.append(total)
    policy.train()
    return np.asarray(rewards, dtype=np.float32)


def rollout_eps(eps, max_steps=500):
    state, _ = env.reset(seed=int(rng.integers(1_000_000)))
    done = False
    steps = 0
    while not done and steps < max_steps:
        if rng.random() < eps:
            action = int(rng.integers(2))
        else:
            action = greedy_action(state)
        nxt, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        buf.append((np.asarray(state, dtype=np.float32), action, float(reward), np.asarray(nxt, dtype=np.float32), bool(terminated or truncated), bool(truncated)))
        state = nxt
        done = terminated or truncated
        if len(buf) >= BATCH:
            train_step()
            if steps % 4 == 0:
                soft_update()
    return steps


def train_step():
    idx = rng.integers(0, len(buf), size=BATCH)
    batch = [buf[int(i)] for i in idx]
    s = torch.from_numpy(np.stack([b[0] for b in batch]))
    a = torch.tensor([b[1] for b in batch], dtype=torch.long).unsqueeze(1)
    r = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    ns = torch.from_numpy(np.stack([b[3] for b in batch]))
    done = torch.tensor([b[4] for b in batch], dtype=torch.float32)
    q = policy(s).gather(1, a).squeeze(1)
    with torch.no_grad():
        na = policy(ns).argmax(1, keepdim=True)
        nq = target(ns).gather(1, na).squeeze(1)
        y = r + GAMMA * nq * (1.0 - done)
    loss = F.smooth_l1_loss(q, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
    opt.step()


@torch.no_grad()
def soft_update(tau=0.005):
    for tp, p in zip(target.parameters(), policy.parameters()):
        tp.copy_((1.0 - tau) * tp + tau * p)


if __name__ == "__main__":
    t0 = time.time()
    base_val = evaluate(VAL_SEEDS)
    best_val = float(base_val.mean())
    best_state = copy.deepcopy(policy.state_dict())
    print(f"start baseline val mean={best_val:.2f} min={base_val.min():.0f} perfect={int((base_val==500).sum())}/{len(VAL_SEEDS)}", flush=True)
    # Fill replay with baseline-greedy plus exploratory transitions before updates.
    for i in range(WARM_START):
        rollout_eps(max(0.35 - 0.003 * i, 0.05))
    initial_eps = 0.30
    final_eps = 0.01
    for ep in range(1, TRAIN_EPISODES + 1):
        frac = min(1.0, ep / 350.0)
        eps = initial_eps + (final_eps - initial_eps) * frac
        steps = rollout_eps(eps)
        if ep % 5 == 0:
            val = evaluate(VAL_SEEDS)
            mean = float(val.mean())
            if mean > best_val:
                best_val = mean
                best_state = copy.deepcopy(policy.state_dict())
                torch.save(best_state, "results/dqn_improved.pt")
                print(f"ep {ep} steps {steps} eps {eps:.3f} NEW BEST val={mean:.2f} min={val.min():.0f} perf={int((val==500).sum())}/{len(VAL_SEEDS)} elapsed={time.time()-t0:.1f}s", flush=True)
        if ep % 25 == 0:
            print(f"ep {ep}/{TRAIN_EPISODES} eps={eps:.3f} steps={steps} best_val={best_val:.2f} elapsed={time.time()-t0:.1f}s", flush=True)
            torch.save(best_state, "results/dqn_improved.pt")
    torch.save(best_state, "results/dqn_improved.pt")
    policy.load_state_dict(best_state)
    all_val = evaluate(VAL_SEEDS)
    eval_train = evaluate(list(range(100)))
    print(f"FINAL val_mean={all_val.mean():.2f} val_min={all_val.min():.0f} perfect={int((all_val==500).sum())}/{len(VAL_SEEDS)}", flush=True)
    print(f"FINAL seeds0-99 mean={eval_train.mean():.2f} min={eval_train.min():.0f} perfect={int((eval_train==500).sum())}/100", flush=True)
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)
