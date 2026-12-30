import os
import json
import numpy as np

def calculate_ipae(json_file_path, fasta_file_path, normalization_factor=31):
    """
    计算跨链相互作用的 iPAE 值。
    
    参数:
        json_file_path (str): AlphaFold2 JSON 文件路径。
        fasta_file_path (str): 对应的 FASTA 文件路径。
        normalization_factor (float): 归一化因子，默认为 31。
    
    返回:
        float: 归一化后的 iPAE 值。
    """
    # 检查 JSON 文件是否存在
    if not os.path.exists(json_file_path):
        raise FileNotFoundError(f"JSON 文件不存在: {json_file_path}")
    
    # 加载 JSON 文件并提取 PAE 矩阵
    with open(json_file_path) as f:
        confidences = json.load(f)
        pae_matrix = np.array(confidences['pae'])
    
    # 读取 FASTA 文件并解析目标链长度
    target_chain_length = None
    with open(fasta_file_path) as fasta_file:
        for line in fasta_file:
            line = line.strip()
            if line.endswith(":"):  # 目标链描述行
                target_chain_length = len(line) - 1
                break
    
    if target_chain_length is None:
        raise ValueError("FASTA 文件中未找到目标链描述行")
    
    # 计算跨链相互作用的 PAE 值
    pae_interaction1 = np.mean(pae_matrix[:target_chain_length, target_chain_length:])
    pae_interaction2 = np.mean(pae_matrix[target_chain_length:, :target_chain_length])
    ipae = round((pae_interaction1 + pae_interaction2) / 2, 2)
    
    # 归一化 iPAE 值
    ipae_normalized = ipae / normalization_factor
    
    return ipae_normalized
if __name__ == "__main__":
# 示例用法
    json_path = "/home/yons/repos/PeptideCLM-master/custom_temp3/output/complex_scores_rank_001_alphafold2_multimer_v3_model_3_seed_000.json"
    fasta_path = "/home/yons/repos/PeptideCLM-master/custom_temp3/temp.fasta"
    try:
        ipae_value = calculate_ipae(json_path, fasta_path)
        print(f"归一化后的 iPAE 值: {ipae_value}")
    except Exception as e:
        print(f"发生错误: {e}")