import copy
import numpy as np
import torch
import torch.nn as nn

N_ACTIONS = 9


class QNet(nn.Module):
    def __init__(self, n_obs, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_obs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, N_ACTIONS))

    def forward(self, x):
        return self.net(x)


class Agent:
    """A trained network plus the feature scaling it was trained with."""

    def __init__(self, net, mu, sd, margin=0.0):
        self.net, self.mu, self.sd, self.margin = net, mu, sd, margin

    @torch.no_grad()
    def q(self, obs):
        x = torch.as_tensor((np.atleast_2d(obs) - self.mu) / self.sd, dtype=torch.float32)
        return self.net(x).numpy()

    def act(self, obs, mask):
        q = self.q(obs)[0]
        q[~mask] = -np.inf
        if mask[0]:                                    # flat: enter only if it clearly beats skip
            best = int(np.argmax(q[1:7])) + 1
            return best if q[best] - q[0] > self.margin else 0
        return int(np.argmax(q))


def train(S, a, r, S2, M2, done, steps=60_000, batch=512, lr=1e-3, tau=0.005, hidden=64, seed=0,
          eval_fn=None, eval_every=3000, verbose=True):
    """Offline Double DQN on counterfactual transitions. Returns (best agent, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = S.mean(0), S.std(0) + 1e-6
    Sn = torch.as_tensor((S - mu) / sd, dtype=torch.float32)
    S2n = torch.as_tensor((S2 - mu) / sd, dtype=torch.float32)
    A = torch.as_tensor(a, dtype=torch.long)
    R = torch.as_tensor(r, dtype=torch.float32)
    D = torch.as_tensor(done, dtype=torch.float32)
    M = torch.as_tensor(M2, dtype=torch.bool)

    online = QNet(S.shape[1], hidden)
    target = copy.deepcopy(online)
    opt = torch.optim.Adam(online.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()

    best, best_score, hist = None, -np.inf, []
    for step in range(1, steps + 1):
        idx = torch.as_tensor(rng.integers(0, len(A), size=batch))
        with torch.no_grad():
            q_next_online = online(S2n[idx]).masked_fill(~M[idx], -1e9)
            a_star = q_next_online.argmax(1, keepdim=True)
            q_next = target(S2n[idx]).gather(1, a_star).squeeze(1)
            y = R[idx] + (1 - D[idx]) * q_next
        q = online(Sn[idx]).gather(1, A[idx].unsqueeze(1)).squeeze(1)
        loss = loss_fn(q, y)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():                                     # Polyak update
            for p, pt in zip(online.parameters(), target.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

        if step % eval_every == 0:
            agent = Agent(copy.deepcopy(online).eval(), mu, sd)
            score = eval_fn(agent) if eval_fn else -loss.item()
            hist.append({"step": step, "loss": loss.item(), "val": score})
            if verbose:
                print(f"  step {step:>6}  loss {loss.item():.4f}  val {score:+.3f}")
            if score > best_score:
                best_score, best = score, agent
    return best, hist


def load_agent(fold, seed, margin=0.0):
    ck = torch.load(f"models/ra_fold{fold}_seed{seed}.pt", weights_only=False)
    net = QNet(ck["n_obs"], ck["cfg"]["hidden"])
    net.load_state_dict(ck["state"])
    return Agent(net.eval(), ck["mu"], ck["sd"], margin)


class EnsembleAgent(Agent):
    """Average Q over several trained networks (same features, same scaling per net)."""

    def __init__(self, agents, margin=0.0):
        self.agents, self.margin = agents, margin

    def q(self, obs):
        return np.mean([a.q(obs) for a in self.agents], axis=0)