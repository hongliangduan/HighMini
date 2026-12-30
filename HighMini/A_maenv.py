
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
from pettingzoo import ParallelEnv
from gymnasium.spaces import Discrete, Box

from pepbert import get_emb
from afcn import cyclicscore, make_model_runner

class CNpepEnv(ParallelEnv):
    metadata = {"name": "CNpepEnv"}

    def __init__(
        self,
        pep,
        protein,
        chain_id,
        max_steps=32,
        reward_log_path="/home/fuxin/lab/css/reward.txt",
        device_index=0,
        model_dir="/data/soft/AF-Model/",
        num_samples=1,
    ):
        """
        多智能体首尾酰胺键环肽设计环境。

        每个智能体控制一个氨基酸位置。所有智能体在每一步同时给出动作，
        共同生成一条完整候选序列。
        """

        pep = str(pep).upper()
        if not pep:
            raise ValueError("初始肽序列不能为空")

       #增加一个X,用来实现设计不同长度
        self.amino_acids = "ADEFGHIKLMNPQRSTVWYX"
        # self.amino_acids = "ACDEFGHIKLMNPQRSTVWY"
        self.num = len(pep)

        self.possible_agents = [
            f"agent_{i}"
            for i in range(self.num)
        ]
        self.agents = self.possible_agents[:]

        self.action_spaces = {
            agent: Discrete(len(self.amino_acids))
            for agent in self.possible_agents
        }

        self.observation_spaces = {
            agent: Box(
                low=-100000000,
                high=10000000,
                shape=(320,),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }

        self.int_p = pep
        self.pep = pep
        self.all_pep = pep

        self.intstep = 0
        self.max_steps = int(max_steps)

        # 上一步由 cyclicscore 评价得到的得分。
        self.prev_score = None

        self.protein = protein
        self.chain = chain_id
        self.reward_log_path = reward_log_path

        log_dir = os.path.dirname(self.reward_log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        self.model_runner = make_model_runner(
            device_index=device_index,
            model_dir=model_dir,
            num_samples=num_samples,
        )

    def reset(self, seed=None, options=None):
        self.intstep = 0
        self.prev_score = None

        if seed is not None:
            np.random.seed(seed)

        self.pep = self.int_p
        self.all_pep = self.pep
        self.agents = self.possible_agents[:]

        pep_feature = self.get_f(self.all_pep)
        self._check_feature_shape(pep_feature)

        observations = {
            agent: pep_feature[i].astype(np.float32)
            for i, agent in enumerate(self.agents)
        }

        infos = {
            agent: {
                "amino": self.pep[i],
                "peptide": self.all_pep,
                "raw_score": None,
                "prev_score": None,
                "delta_score": None,
                "reward": None,
            }
            for i, agent in enumerate(self.agents)
        }

        return observations, infos

    def step(self, actions):
        if not self.agents:
            raise RuntimeError(
                "当前episode已经结束，请先调用reset()再调用step()"
            )

        self.intstep += 1

        print(f"{'=' * 50}{self.intstep}{'=' * 50}")

        current_agents = self.agents[:]

        # =========================
        # 1. Check actions
        # =========================
        action_dim = len(self.amino_acids)

        for agent in self.possible_agents:
            if agent not in actions:
                raise ValueError(f"缺少 {agent} 的动作")

            action = int(actions[agent])

            if not (0 <= action < action_dim):
                raise ValueError(
                    f"Agent {agent} 的动作 {action} 超出范围 "
                    f"[0, {action_dim - 1}]"
                )

        # =========================
        # 2. Generate new peptide
        # =========================
        self.pep = "".join(
            self.amino_acids[int(actions[agent])]
            for agent in self.possible_agents
        )
        self.all_pep = self.pep

        pep_features = self.get_f(self.all_pep)
        self._check_feature_shape(pep_features)

        observations = {
            agent: pep_features[i].astype(np.float32)
            for i, agent in enumerate(current_agents)
        }

        peptide = [self.all_pep]
        hpep = [pep.replace("X", "") for pep in peptide]

        print(f"peptide = {peptide}    hpep = {hpep}")
       

        # =========================
        # 3. Calculate score
        # =========================
        r, s = cyclicscore(
            "",
            self.protein,
            hpep,
            self.model_runner,
            self.chain,
            keep_temp=True,
        )

        s = self._to_float(s)

        print("r:", r)
        print("score:", s)

        # =========================
        # 4. Calculate reward
        # =========================
        old_prev_score = self.prev_score

        reward = self.get_r(
            score=s,
            prev_score=old_prev_score,
        )

        if old_prev_score is None:
            delta_score = None
        else:
            delta_score = s - old_prev_score

        # =========================
        # 5. Write reward log
        # =========================
        self._write_reward_log(
            peptide=self.all_pep,
            hpep=hpep,
            raw_score=s,
            prev_score=old_prev_score,
            delta_score=delta_score,
            reward=reward,
        )

        rewards = {
            agent: reward
            for agent in current_agents
        }

        terminated = False
        truncated = self.intstep >= self.max_steps

        terminations = {
            agent: terminated
            for agent in current_agents
        }

        truncations = {
            agent: truncated
            for agent in current_agents
        }

        infos = {
            agent: {
                "amino": self.pep[i],
                "peptide": self.all_pep,
                "hpep": hpep,
                "raw_score": s,
                "prev_score": old_prev_score,
                "delta_score": delta_score,
                "reward": reward,
            }
            for i, agent in enumerate(current_agents)
        }

        self.prev_score = s

        if truncated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _write_reward_log(
        self,
        peptide,
        hpep,
        raw_score,
        prev_score,
        delta_score,
        reward,
    ):
        with open(self.reward_log_path, "a", encoding="utf-8") as f:
            f.write(
                f"step: {self.intstep}, "
                f"peptide: {peptide}, "
                f"hpep: {hpep}, "
                f"raw_score: {raw_score}, "
                f"prev_score: {prev_score}, "
                f"delta_score: {delta_score}, "
                f"reward: {reward}\n"
            )

    def render(self):
        print(f"Current peptide: {self.all_pep}")

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def get_f(self, allpep):
        """
        获取肽序列 embedding。

        外部函数 get_emb(allpep) 应返回形状为：
            [peptide_length, 320]
        """

        feature = get_emb(allpep)
        return feature

    def get_r(self, score, prev_score=None):
        target = 0.85
        soft_line = 0.70

        score = float(np.clip(score, 0.0, 1.0))

        if prev_score is not None:
            prev_score = float(np.clip(prev_score, 0.0, 1.0))

        # =========================
        # 1. Basic score reward
        # =========================
        if score >= soft_line:
            r_score = 0.2 + 2.0 * (score - soft_line)
        else:
            r_score = -5.0 * (soft_line - score)

        # =========================
        # 2. Approach-target reward
        # =========================
        r_approach = max(
            0.0,
            np.tanh(10.0 * (score - 0.80)),
        )

        # =========================
        # 3. High-score bonus
        # =========================
        if score >= target:
            r_high = 1.5 + 4.0 * (score - target) / (1.0 - target)
        else:
            r_high = 0.0

        # =========================
        # 4. Improvement reward
        # =========================
        if prev_score is not None:
            delta = score - prev_score
            r_delta = 4.0 * max(0.0, min(delta, 0.10))
        else:
            r_delta = 0.0

        # =========================
        # 5. Total reward
        # =========================
       
        # r_delta 会被计算，但不加入总奖励。
        reward = r_score + r_approach + r_high

        reward = np.clip(reward, -3.0, 8.0)

        return float(reward)

    def _check_feature_shape(self, feature):
        """
        检查 embedding 形状。

        期望：
            feature.shape[0] == peptide length
            feature.shape[1] == 320
        """

        feature = np.asarray(feature)

        if feature.ndim != 2:
            raise ValueError(
                "embedding必须是二维数组: "
                f"feature.shape={feature.shape}"
            )

        if feature.shape[0] != self.num:
            raise ValueError(
                "embedding长度和肽长度不一致: "
                f"feature.shape={feature.shape}, "
                f"peptide_length={self.num}"
            )

        if feature.shape[1] != 320:
            raise ValueError(
                "embedding维度不是320: "
                f"feature.shape={feature.shape}"
            )

    def _to_float(self, x):
        """
        将 cyclicscore 输出的 score 转换为 Python float。

        支持：
            float
            int
            numpy scalar / array
            list / tuple
            torch tensor
        """

        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()

        arr = np.asarray(x).reshape(-1)

        if arr.size == 0:
            raise ValueError("cyclicscore 返回的 score 为空")

        return float(arr[0])







if __name__ == "__main__":
    pep='AAAAAAAAACCC'
    protein= "/home/fuxin/lab/css/Dakerpdb/4et7.pdb"
    chain_id = "A"
    env = CNpepEnv(pep,protein,chain_id)

    agent_order = list(env.agents)
    state_dim = env.observation_space(agent_order[0]).shape[0]
    action_dim = env.action_space(agent_order[0]).n
    print('agent_order:',agent_order)
    print('state_dim:',state_dim)
    print('action_dim:',action_dim)
    
    
    
    # parallel_api_test(env, num_cycles=10)

    
    obs, infos = env.reset(seed=42)
    # print(obs)
    print("="*50 + " 测试用例1 " + "="*50)
    actions_1 = {
        "agent_0": 0,   
        "agent_1": 0,  
        "agent_2": 0,  
        "agent_3": 0,  
        "agent_4": 0,   
        "agent_5": 0,  
        "agent_6": 0,  
        "agent_7": 0,
        "agent_8": 0,   
        "agent_9": 1,  
        "agent_10": 1,  
        "agent_11": 1  
   
  
    }
    obs_1, rewards_1, term_1, trunc_1, infos_1 = env.step(actions_1)
    print(rewards_1)