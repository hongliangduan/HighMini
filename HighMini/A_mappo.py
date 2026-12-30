# Independent-Actor MAPPO for PettingZoo ParallelEnv peptide design.
# Actor: per-position PepBERT embedding (320-d) + cyclic positional encoding (3-d)
# Critic: mean-pooled whole-peptide PepBERT embedding (320-d) -> V(seq)

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

class Actor(nn.Module):
    def __init__(self, obs_dim=323, action_dim=20, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, obs):
        """
        obs:
            [obs_dim] or [batch, obs_dim]

        return:
            Categorical distribution over amino-acid actions.
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        logits = self.net(obs)
        return Categorical(logits=logits)


class CentralizedCritic(nn.Module):
    def __init__(self, state_dim=320, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        """
        state:
            [state_dim] or [batch, state_dim]

        return:
            [batch]
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)

        return self.net(state).squeeze(-1)


class SharedMAPPO:
    """
    MAPPO with independent Actor networks.

    Important change from the shared-actor version:
        Old:
            self.actor = Actor(...)

        New:
            self.actors = nn.ModuleDict({
                "agent_0": Actor(...),
                "agent_1": Actor(...),
                ...
            })

    Therefore, each peptide position learns its own policy.
    The centralized critic is still shared and evaluates the whole peptide state.
    """

    def __init__(
        self,
        env,
        obs_dim=320,
        action_dim=20,
        hidden_dim=256,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        update_epochs=4,
        max_grad_norm=0.5,
        device="cuda",
    ):
        self.env = env
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Keep the same agent order throughout rollout and update.
        # Each agent corresponds to one residue position in the peptide.
        self.agents = list(env.possible_agents)
        self.num_agents = len(self.agents)

        # Raw PepBERT feature dimension and cyclic positional-encoding dimension.
        self.raw_obs_dim = obs_dim
        self.cyclic_pos_dim = 3
        self.actor_obs_dim = self.raw_obs_dim + self.cyclic_pos_dim

        # Each position-specific Actor receives:
        # [PepBERT feature (320-d) || cyclic positional encoding (3-d)].
        # Therefore, the Actor input dimension is 323 by default.
        self.actors = nn.ModuleDict({
            agent: Actor(
                obs_dim=self.actor_obs_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim,
            )
            for agent in self.agents
        }).to(self.device)

        # The centralized Critic receives only the raw PepBERT features.
        # Its global state is obtained by mean pooling [num_agents, 320] -> [320].
        self.critic = CentralizedCritic(
            state_dim=self.raw_obs_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        actor_parameters = []
        for actor in self.actors.values():
            actor_parameters.extend(list(actor.parameters()))

        self.optimizer = optim.Adam(
            actor_parameters + list(self.critic.parameters()),
            lr=lr,
        )

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.update_epochs = update_epochs
        self.max_grad_norm = max_grad_norm

    def _get_raw_obs_np(self, obs_dict):
        """
        Collect the raw PepBERT feature for every residue position.

        Environment output:
            obs_dict[agent]: [raw_obs_dim]

        Return:
            raw_obs: [num_agents, raw_obs_dim]
        """
        raw_obs = np.stack(
            [obs_dict[agent] for agent in self.agents],
            axis=0,
        ).astype(np.float32)

        if raw_obs.shape != (self.num_agents, self.raw_obs_dim):
            raise ValueError(
                f"Environment observation shape is {raw_obs.shape}, "
                f"but expected ({self.num_agents}, {self.raw_obs_dim}). "
                f"Check obs_dim and the environment observations."
            )

        return raw_obs

    def _cyclic_position_encoding(self, length):
        """
        Generate a 3-dimensional cyclic positional encoding.

        For residue position i in a peptide of length L:
            [sin(2*pi*i/L), cos(2*pi*i/L), i/max(L-1, 1)]

        Return:
            pos_feats: [length, 3]
        """
        if length <= 0:
            raise ValueError("Peptide length must be positive.")

        pos_feats = []

        for i in range(length):
            angle = 2.0 * np.pi * i / length

            pos_feats.append([
                np.sin(angle),
                np.cos(angle),
                i / max(length - 1, 1),
            ])

        return np.asarray(pos_feats, dtype=np.float32)

    def obs_dict_to_tensor(self, obs_dict):
        """
        Append the cyclic positional encoding to the END of each
        position-specific PepBERT feature.

        Raw input:
            raw_obs: [num_agents, 320]

        Actor input:
            actor_obs: [num_agents, 323]
            actor_obs[i] = concat(raw_obs[i], pos_encoding[i])

        """
        raw_obs = self._get_raw_obs_np(obs_dict)

        # One positional-encoding vector for each residue/agent.
        pos_feats = self._cyclic_position_encoding(
            length=raw_obs.shape[0]
        )

        # Concatenate CPE after the 320-dimensional PepBERT feature.
        actor_obs = np.concatenate(
            [raw_obs, pos_feats],
            axis=1,
        ).astype(np.float32)

        if actor_obs.shape[1] != self.actor_obs_dim:
            raise ValueError(
                f"Actor observation dimension is {actor_obs.shape[1]}, "
                f"but Actor expects {self.actor_obs_dim}."
            )

        return torch.tensor(
            actor_obs,
            dtype=torch.float32,
            device=self.device,
        )

    def get_global_state(self, obs_dict):
        """
        Build the centralized Critic state from raw PepBERT features only.

        Step 1:
            raw position features: [num_agents, 320]

        Step 2:
            mean pooling over residue positions: [320]

        The 3-dimensional cyclic positional encoding is used by the Actors,
        but is not appended to the Critic state.
        """
        raw_obs = self._get_raw_obs_np(obs_dict)
        state = np.mean(raw_obs, axis=0).astype(np.float32)

        return torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        )

    def select_actions(self, obs_dict):
        """
        Use each agent's own Actor to sample its action.

        return:
            actions: dict used by PettingZoo ParallelEnv
            actor_obs_tensor: [num_agents, raw_obs_dim + 3]
            state_tensor: [raw_obs_dim]
            actions_tensor: [num_agents]
            log_probs_tensor: [num_agents]
            value: scalar tensor
        """
        actor_obs_tensor = self.obs_dict_to_tensor(obs_dict)
        state_tensor = self.get_global_state(obs_dict)

        actions_list = []
        log_probs_list = []

        with torch.no_grad():
            for i, agent in enumerate(self.agents):
                dist = self.actors[agent](actor_obs_tensor[i])
                action = dist.sample()          # shape: [1]
                log_prob = dist.log_prob(action) # shape: [1]

                actions_list.append(action.squeeze(0))
                log_probs_list.append(log_prob.squeeze(0))

            actions_tensor = torch.stack(actions_list, dim=0)
            log_probs_tensor = torch.stack(log_probs_list, dim=0)
            value = self.critic(state_tensor).squeeze(0)

        actions = {
            agent: int(actions_tensor[i].item())
            for i, agent in enumerate(self.agents)
        }

        return actions, actor_obs_tensor, state_tensor, actions_tensor, log_probs_tensor, value

    def collect_rollout(self, rollout_steps=16):
        buffer = {
            "obs": [],
            "states": [],
            "actions": [],
            "log_probs": [],
            "rewards": [],
            "dones": [],
            "values": [],
        }

        reset_result = self.env.reset()
        if isinstance(reset_result, tuple):
            obs_dict, infos = reset_result
        else:
            obs_dict, infos = reset_result, {}

        for _ in range(rollout_steps):
            (
                actions,
                obs_tensor,
                state_tensor,
                actions_tensor,
                log_probs_tensor,
                value,
            ) = self.select_actions(obs_dict)

            next_obs, rewards, terminations, truncations, infos = self.env.step(actions)

            # Your peptide environment uses the same global reward for all agents.
            # If different agents have different rewards later, this part needs redesign.
            reward = float(list(rewards.values())[0])
            done = bool(any(terminations.values()) or any(truncations.values()))

            buffer["obs"].append(obs_tensor)
            buffer["states"].append(state_tensor)
            buffer["actions"].append(actions_tensor)
            buffer["log_probs"].append(log_probs_tensor)
            buffer["rewards"].append(reward)
            buffer["dones"].append(float(done))
            buffer["values"].append(value)

            obs_dict = next_obs

            if done:
                reset_result = self.env.reset()
                if isinstance(reset_result, tuple):
                    obs_dict, infos = reset_result
                else:
                    obs_dict, infos = reset_result, {}

        return buffer

    def compute_advantages(self, rewards, dones, values):
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)
        values = torch.stack(values).detach()

        advantages = torch.zeros_like(rewards, device=self.device)
        gae = torch.tensor(0.0, device=self.device)
        next_value = torch.tensor(0.0, device=self.device)

        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
            next_value = values[t]

        returns = advantages + values
        return advantages, returns

    def update(self, buffer):
        obs = torch.stack(buffer["obs"])                         # [T, num_agents, 323]
        states = torch.stack(buffer["states"])                   # [T, 320]
        actions = torch.stack(buffer["actions"])                 # [T, num_agents]
        old_log_probs = torch.stack(buffer["log_probs"]).detach() # [T, num_agents]

        advantages, returns = self.compute_advantages(
            buffer["rewards"],
            buffer["dones"],
            buffer["values"],
        )

        # Avoid NaN when rollout_steps is 1.
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        T = obs.shape[0]

        last_loss = None
        last_critic_loss = None
        last_actor_loss = None
        last_entropy = None

        for _ in range(self.update_epochs):
            total_actor_loss = torch.tensor(0.0, device=self.device)
            total_entropy = torch.tensor(0.0, device=self.device)

            for t in range(T):
                new_log_probs_list = []
                entropy_list = []

                # Each agent is evaluated by its own Actor.
                for i, agent in enumerate(self.agents):
                    dist = self.actors[agent](obs[t, i])

                    action_i = actions[t, i].unsqueeze(0)
                    new_log_prob_i = dist.log_prob(action_i).squeeze(0)
                    entropy_i = dist.entropy().squeeze(0)

                    new_log_probs_list.append(new_log_prob_i)
                    entropy_list.append(entropy_i)

                new_log_probs = torch.stack(new_log_probs_list, dim=0) # [num_agents]
                entropy = torch.stack(entropy_list, dim=0).mean()

                ratio = torch.exp(new_log_probs - old_log_probs[t])    # [num_agents]

                # One global advantage is shared by all peptide-position agents.
                adv = advantages[t]

                surr1 = ratio * adv
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_eps,
                    1.0 + self.clip_eps,
                ) * adv

                actor_loss = -torch.min(surr1, surr2).mean()

                total_actor_loss = total_actor_loss + actor_loss
                total_entropy = total_entropy + entropy

            values_pred = self.critic(states)
            critic_loss = nn.MSELoss()(values_pred, returns)

            actor_loss_mean = total_actor_loss / T
            entropy_mean = total_entropy / T

            loss = (
                actor_loss_mean
                + self.value_coef * critic_loss
                - self.entropy_coef * entropy_mean
            )

            self.optimizer.zero_grad()
            loss.backward()

            all_parameters = list(self.actors.parameters()) + list(self.critic.parameters())
            torch.nn.utils.clip_grad_norm_(
                all_parameters,
                max_norm=self.max_grad_norm,
            )

            self.optimizer.step()

            last_loss = loss
            last_critic_loss = critic_loss
            last_actor_loss = actor_loss_mean
            last_entropy = entropy_mean

        return {
            "loss": float(last_loss.item()),
            "actor_loss": float(last_actor_loss.item()),
            "critic_loss": float(last_critic_loss.item()),
            "entropy": float(last_entropy.item()),
            "mean_reward": float(np.mean(buffer["rewards"])),
            "max_reward": float(np.max(buffer["rewards"])),
            "min_reward": float(np.min(buffer["rewards"])),
        }

    def train(self, total_updates=500, rollout_steps=16):
        for update in range(total_updates):
            buffer = self.collect_rollout(rollout_steps=rollout_steps)
            info = self.update(buffer)

            print(
                f"Update {update + 1}/{total_updates} | "
                f"mean_reward={info['mean_reward']:.4f} | "
                f"max_reward={info['max_reward']:.4f} | "
                f"min_reward={info['min_reward']:.4f} | "
                f"actor_loss={info['actor_loss']:.4f} | "
                f"critic_loss={info['critic_loss']:.4f} | "
                f"entropy={info['entropy']:.4f} | "
                f"loss={info['loss']:.4f}"
            )

    def save(self, save_dir, prefix="mappo"):
        """
        Save all independent Actors and the centralized Critic.

        Files:
            {prefix}_actors.pth
            {prefix}_critic.pth
        """
        os.makedirs(save_dir, exist_ok=True)
        torch.save(
            self.actors.state_dict(),
            os.path.join(save_dir, f"{prefix}_actors.pth"),
        )
        torch.save(
            self.critic.state_dict(),
            os.path.join(save_dir, f"{prefix}_critic.pth"),
        )

    def load(self, save_dir, prefix="mappo", map_location=None):
        """
        Load all independent Actors and the centralized Critic.
        """
        if map_location is None:
            map_location = self.device

        self.actors.load_state_dict(
            torch.load(
                os.path.join(save_dir, f"{prefix}_actors.pth"),
                map_location=map_location,
            )
        )
        self.critic.load_state_dict(
            torch.load(
                os.path.join(save_dir, f"{prefix}_critic.pth"),
                map_location=map_location,
            )
        )













# class Actor(nn.Module):
#     def __init__(self, obs_dim=323, action_dim=20, hidden_dim=512):
#         super().__init__()

#         self.net = nn.Sequential(
#             nn.Linear(obs_dim, hidden_dim),
#             nn.ReLU(),

#             nn.Linear(hidden_dim, hidden_dim),
#             nn.ReLU(),

#             nn.Linear(hidden_dim, action_dim),
#         )

#     def forward(self, obs):
#         """
#         obs:
#             [num_agents, actor_obs_dim] or [batch, actor_obs_dim]

#         return:
#             Categorical distribution over amino-acid actions.
#         """
#         logits = self.net(obs)
#         return Categorical(logits=logits)


# class CentralizedCritic(nn.Module):
#     def __init__(self, state_dim=320, hidden_dim=512):
#         super().__init__()

#         self.net = nn.Sequential(
#             nn.Linear(state_dim, hidden_dim),
#             nn.ReLU(),

#             nn.Linear(hidden_dim, hidden_dim),
#             nn.ReLU(),

#             nn.Linear(hidden_dim, 1),
#         )

#     def forward(self, state):
#         """
#         state:
#             [batch, state_dim]

#         return:
#             [batch]
#         """
#         return self.net(state).squeeze(-1)


# class SharedMAPPO:
#     def __init__(
#         self,
#         env,
#         obs_dim=320,
#         action_dim=20,
#         hidden_dim=512,
#         lr=3e-4,
#         gamma=0.99,
#         gae_lambda=0.95,
#         clip_eps=0.2,
#         entropy_coef=0.01,
#         value_coef=0.5,
#         update_epochs=4,
#         max_grad_norm=0.5,
#         device="cuda",
#         use_actor_cyclic_pos_encoding=True,
#     ):
#         """
#         Parameters
#         ----------
#         env:
#             PettingZoo ParallelEnv.

#         obs_dim:
#             Raw environment observation dimension.
#             For your PepBERT embedding, this should be 320.

#         use_actor_cyclic_pos_encoding:
#             If True, add 3-dimensional cyclic positional encoding to actor input only.
#             Critic always uses raw 320-dimensional mean-pooled state.
#         """
#         self.env = env
#         self.device = torch.device(device if torch.cuda.is_available() else "cpu")

#         self.agents = list(env.possible_agents)
#         self.num_agents = len(self.agents)

#         self.raw_obs_dim = obs_dim
#         self.use_actor_cyclic_pos_encoding = use_actor_cyclic_pos_encoding

#         self.pos_dim = 3 if self.use_actor_cyclic_pos_encoding else 0
#         self.actor_obs_dim = self.raw_obs_dim + self.pos_dim

#         # Critic does NOT use cyclic positional encoding.
#         self.critic_state_dim = self.raw_obs_dim

#         self.actor = Actor(
#             obs_dim=self.actor_obs_dim,
#             action_dim=action_dim,
#             hidden_dim=hidden_dim,
#         ).to(self.device)

#         self.critic = CentralizedCritic(
#             state_dim=self.critic_state_dim,
#             hidden_dim=hidden_dim,
#         ).to(self.device)

#         self.optimizer = optim.Adam(
#             list(self.actor.parameters()) + list(self.critic.parameters()),
#             lr=lr,
#         )

#         self.gamma = gamma
#         self.gae_lambda = gae_lambda
#         self.clip_eps = clip_eps
#         self.entropy_coef = entropy_coef
#         self.value_coef = value_coef
#         self.update_epochs = update_epochs
#         self.max_grad_norm = max_grad_norm

#     def _get_raw_obs_np(self, obs_dict):
#         """
#         Convert obs_dict to numpy array.

#         Environment output:
#             obs_dict = {
#                 "agent_0": shape [320],
#                 "agent_1": shape [320],
#                 ...
#             }

#         Return:
#             obs: shape [num_agents, 320]
#         """
#         obs = np.stack(
#             [obs_dict[agent] for agent in self.agents],
#             axis=0
#         ).astype(np.float32)

#         if obs.shape[1] != self.raw_obs_dim:
#             raise ValueError(
#                 f"Environment output embedding dimension is {obs.shape[1]}, "
#                 f"but SharedMAPPO expects raw dimension {self.raw_obs_dim}. "
#                 f"For your current PepBERT environment, set OBS_DIM = 320."
#             )

#         return obs

#     def _cyclic_position_encoding(self, length):
#         """
#         Generate 3-dimensional cyclic position encoding.

#         For position i in a cyclic peptide of length L:

#             pos_i = [
#                 sin(2*pi*i/L),
#                 cos(2*pi*i/L),
#                 i/(L-1)
#             ]

#         Return:
#             pos_feats: shape [L, 3]
#         """
#         pos_feats = []

#         for i in range(length):
#             angle = 2.0 * np.pi * i / length

#             pos_feats.append(
#                 [
#                     np.sin(angle),
#                     np.cos(angle),
#                     i / max(length - 1, 1),
#                 ]
#             )

#         return np.array(pos_feats, dtype=np.float32)

#     def _add_actor_cyclic_position_encoding(self, raw_obs):
#         """
#         Add cyclic positional encoding to actor input only.

#         Input:
#             raw_obs: shape [num_agents, 320]

#         Output:
#             actor_obs: shape [num_agents, 323]
#         """
#         if not self.use_actor_cyclic_pos_encoding:
#             return raw_obs

#         length = raw_obs.shape[0]
#         pos_feats = self._cyclic_position_encoding(length)

#         actor_obs = np.concatenate(
#             [raw_obs, pos_feats],
#             axis=1
#         ).astype(np.float32)

#         if actor_obs.shape[1] != self.actor_obs_dim:
#             raise ValueError(
#                 f"Actor observation dimension is {actor_obs.shape[1]}, "
#                 f"but actor expects {self.actor_obs_dim}."
#             )

#         return actor_obs

#     def obs_dict_to_actor_tensor(self, obs_dict):
#         """
#         Convert observation dictionary to actor tensor.

#         Environment output:
#             [num_agents, 320]

#         Actor input after cyclic positional encoding:
#             [num_agents, 323]
#         """
#         raw_obs = self._get_raw_obs_np(obs_dict)
#         actor_obs = self._add_actor_cyclic_position_encoding(raw_obs)

#         return torch.tensor(
#             actor_obs,
#             dtype=torch.float32,
#             device=self.device
#         )

#     def get_critic_state(self, obs_dict):
#         """
#         Convert all raw position embeddings into one critic state.

#         Important:
#             The critic does NOT receive cyclic positional encoding.

#         Step 1:
#             raw obs: [num_agents, 320]

#         Step 2:
#             mean pooling over positions:
#             [320]
#         """
#         raw_obs = self._get_raw_obs_np(obs_dict)

#         state = np.mean(raw_obs, axis=0).astype(np.float32)

#         return torch.tensor(
#             state,
#             dtype=torch.float32,
#             device=self.device
#         )

#     def select_actions(self, obs_dict):
#         actor_obs_tensor = self.obs_dict_to_actor_tensor(obs_dict)
#         critic_state_tensor = self.get_critic_state(obs_dict)

#         with torch.no_grad():
#             dist = self.actor(actor_obs_tensor)

#             actions_tensor = dist.sample()
#             log_probs = dist.log_prob(actions_tensor)

#             value = self.critic(
#                 critic_state_tensor.unsqueeze(0)
#             ).squeeze(0)

#         actions = {
#             agent: int(actions_tensor[i].item())
#             for i, agent in enumerate(self.agents)
#         }

#         return (
#             actions,
#             actor_obs_tensor,
#             critic_state_tensor,
#             actions_tensor,
#             log_probs,
#             value,
#         )

#     def collect_rollout(self, rollout_steps=16):
#         buffer = {
#             "actor_obs": [],
#             "critic_states": [],
#             "actions": [],
#             "log_probs": [],
#             "rewards": [],
#             "dones": [],
#             "values": [],
#         }

#         reset_result = self.env.reset()

#         if isinstance(reset_result, tuple):
#             obs_dict, infos = reset_result
#         else:
#             obs_dict, infos = reset_result, {}

#         for _ in range(rollout_steps):
#             (
#                 actions,
#                 actor_obs_tensor,
#                 critic_state_tensor,
#                 actions_tensor,
#                 log_probs,
#                 value,
#             ) = self.select_actions(obs_dict)

#             next_obs, rewards, terminations, truncations, infos = self.env.step(actions)

#             # Your peptide environment uses the same global reward for all agents.
#             reward = float(list(rewards.values())[0])

#             done = bool(
#                 any(terminations.values())
#                 or any(truncations.values())
#             )

#             buffer["actor_obs"].append(actor_obs_tensor)
#             buffer["critic_states"].append(critic_state_tensor)
#             buffer["actions"].append(actions_tensor)
#             buffer["log_probs"].append(log_probs)
#             buffer["rewards"].append(reward)
#             buffer["dones"].append(float(done))
#             buffer["values"].append(value)

#             obs_dict = next_obs

#             if done:
#                 reset_result = self.env.reset()

#                 if isinstance(reset_result, tuple):
#                     obs_dict, infos = reset_result
#                 else:
#                     obs_dict, infos = reset_result, {}

#         return buffer

#     def compute_advantages(self, rewards, dones, values):
#         rewards = torch.tensor(
#             rewards,
#             dtype=torch.float32,
#             device=self.device
#         )

#         dones = torch.tensor(
#             dones,
#             dtype=torch.float32,
#             device=self.device
#         )

#         values = torch.stack(values).detach()

#         advantages = torch.zeros_like(
#             rewards,
#             device=self.device
#         )

#         gae = torch.tensor(0.0, device=self.device)
#         next_value = torch.tensor(0.0, device=self.device)

#         for t in reversed(range(len(rewards))):
#             mask = 1.0 - dones[t]

#             delta = (
#                 rewards[t]
#                 + self.gamma * next_value * mask
#                 - values[t]
#             )

#             gae = (
#                 delta
#                 + self.gamma
#                 * self.gae_lambda
#                 * mask
#                 * gae
#             )

#             advantages[t] = gae
#             next_value = values[t]

#         returns = advantages + values

#         return advantages, returns

#     def update(self, buffer):
#         actor_obs = torch.stack(buffer["actor_obs"])
#         # [T, num_agents, 323]

#         critic_states = torch.stack(buffer["critic_states"])
#         # [T, 320]

#         actions = torch.stack(buffer["actions"])
#         # [T, num_agents]

#         old_log_probs = torch.stack(
#             buffer["log_probs"]
#         ).detach()
#         # [T, num_agents]

#         advantages, returns = self.compute_advantages(
#             buffer["rewards"],
#             buffer["dones"],
#             buffer["values"],
#         )

#         # Avoid NaN when rollout_steps is 1.
#         if len(advantages) > 1:
#             advantages = (
#                 advantages - advantages.mean()
#             ) / (advantages.std() + 1e-8)

#         T = actor_obs.shape[0]

#         last_loss = None
#         last_critic_loss = None
#         last_actor_loss = None
#         last_entropy = None

#         for _ in range(self.update_epochs):
#             total_actor_loss = 0.0
#             total_entropy = 0.0

#             for t in range(T):
#                 dist = self.actor(actor_obs[t])

#                 new_log_probs = dist.log_prob(actions[t])
#                 entropy = dist.entropy().mean()

#                 ratio = torch.exp(
#                     new_log_probs - old_log_probs[t]
#                 )

#                 # One global advantage is shared by all peptide-position agents.
#                 adv = advantages[t]

#                 surr1 = ratio * adv

#                 surr2 = torch.clamp(
#                     ratio,
#                     1.0 - self.clip_eps,
#                     1.0 + self.clip_eps,
#                 ) * adv

#                 actor_loss = -torch.min(
#                     surr1,
#                     surr2
#                 ).mean()

#                 total_actor_loss = total_actor_loss + actor_loss
#                 total_entropy = total_entropy + entropy

#             values_pred = self.critic(critic_states)

#             critic_loss = nn.MSELoss()(
#                 values_pred,
#                 returns
#             )

#             actor_loss_mean = total_actor_loss / T
#             entropy_mean = total_entropy / T

#             loss = (
#                 actor_loss_mean
#                 + self.value_coef * critic_loss
#                 - self.entropy_coef * entropy_mean
#             )

#             self.optimizer.zero_grad()
#             loss.backward()

#             torch.nn.utils.clip_grad_norm_(
#                 list(self.actor.parameters())
#                 + list(self.critic.parameters()),
#                 max_norm=self.max_grad_norm,
#             )

#             self.optimizer.step()

#             last_loss = loss
#             last_critic_loss = critic_loss
#             last_actor_loss = actor_loss_mean
#             last_entropy = entropy_mean

#         return {
#             "loss": float(last_loss.item()),
#             "actor_loss": float(last_actor_loss.item()),
#             "critic_loss": float(last_critic_loss.item()),
#             "entropy": float(last_entropy.item()),
#             "mean_reward": float(np.mean(buffer["rewards"])),
#             "max_reward": float(np.max(buffer["rewards"])),
#             "min_reward": float(np.min(buffer["rewards"])),
#         }

#     def save(self, save_dir, prefix="mappo"):
#         os.makedirs(save_dir, exist_ok=True)

#         torch.save(
#             self.actor.state_dict(),
#             os.path.join(save_dir, f"{prefix}_actor.pth")
#         )

#         torch.save(
#             self.critic.state_dict(),
#             os.path.join(save_dir, f"{prefix}_critic.pth")
#         )

#     def load(self, save_dir, prefix="mappo", map_location=None):
#         if map_location is None:
#             map_location = self.device

#         self.actor.load_state_dict(
#             torch.load(
#                 os.path.join(save_dir, f"{prefix}_actor.pth"),
#                 map_location=map_location
#             )
#         )

#         self.critic.load_state_dict(
#             torch.load(
#                 os.path.join(save_dir, f"{prefix}_critic.pth"),
#                 map_location=map_location
#             )
#         )
