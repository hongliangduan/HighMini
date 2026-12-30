#查看enable_cyclic_offset设置的值。这里是酰胺键成环，要设置为TURE



import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import typing
import copy
from json import JSONDecodeError
from pathlib import Path
from time import time
from typing import Final, List, cast
import csv
import jax
from af_finetune.common.config import (
    BUCKETS,
    CONFORMER_MAX_ITERATIONS,
    FLASH_ATTENTION_IMPLEMENTATION_FOR_INFER,
    NUM_DIFFUSION_SAMPLES_FOR_INFER,
    NUM_RECYCLES_FOR_INFER,
    NUM_SEEDS,
    SAVE_EMBEDDINGS,
)
from af_finetune.model_runner import ModelRunner
from af_finetune.utils.data_utils import (
    load_yaml_as_dict,
    mock_data_pipeline_config,
    mock_protein_chain,
    mock_sequence_id,
)
from af_finetune.utils.infer_utils import process_fold_input, write_fold_input_json
from af_finetune.utils.input_utils import (
    ChainType,
    ModifiedResidueId,
    load_af3_inputs_from_json,
    mock_peptiede_af3_input,
)
from af_finetune.utils.model_utils import make_infer_config
from alphafold3.common.folding_input import BondAtomId, Input
from alphafold3.data.pipeline import DataPipeline
from alphafold3.jax.attention import attention
from Bio.PDB import PDBIO, Model, PDBParser, Selection
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure
from loguru import logger

# from structure.structure_scoresaf3 import get_confidences

from structure_scoresaf3 import get_confidences
import shutil


BUCKETS: Final[List[int]] = [
    512,
]  # 要设置比复合物长度更大的值，最好为8的倍数

AA_THREE_TO_ONE = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}

#需要将序列设置
def extract_sequence_from_pdb(pdb_file, chain_id="A"):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)
    chain = next((model[chain_id] for model in structure if chain_id in model), None)
    if chain is None:
        raise ValueError(f"Chain {chain_id} not found.")
    # sequence = "MGADIEVTTTIDEDVDNTVCSLREAVELINKRNSSDSTVVASVKDGYHGCGNKDASSNIILQRDKEYTLNSRITITAPLTISTAKNDSTLVDTDQPGSHNATIKMAGTDQLFKIDDESVEKASFSVLLSDLNLQGAGANSKVLTGGLILNHEKLTIQNSRLTGGYANQGGVIYNQGFASKSDRTFGFVYIVNSLIQNNKAAQGGVIYSEQPLFLITQSVIRDNEVSNTSGSLFFSQDSFDDESTGEYVVQRAIGLSNSTVFHNKGGFITNVRDGMFVNNITMIKNDKGLFLEAPQGNASISNSILVGNTINCQANSTDKAIIQSNLVTTECNRNASVKVPNILYPANQKLIAGSTDEGVCDVASKDGLLCPFNTPKDSFLGFFKPRLLESYNTLADSLIINKGRLYSDGTSVGLASCETLDQRGKRRTGYDELCDLGAIEYIGLNDIFEAQKIEWHELEHHHHHH"
    
    sequence = ""
    for residue in chain:
        if residue.get_id()[0] == " ":
            res_name = residue.get_resname()
            sequence += AA_THREE_TO_ONE.get(res_name, "")
    return sequence


def make_model_runner(
    device_index: int = 0,
    model_dir: str = "af3_model",
    num_samples: int = NUM_DIFFUSION_SAMPLES_FOR_INFER,
) -> ModelRunner:
    print("Available GPUs in make_model_runner:", jax.local_devices(backend="gpu"))
    device = jax.local_devices(backend="gpu")[device_index]

    model_runner = ModelRunner(
        config=make_infer_config(
            flash_attention_implementation=cast(
                attention.Implementation, FLASH_ATTENTION_IMPLEMENTATION_FOR_INFER
            ),
            num_diffusion_samples=num_samples,
            num_recycles=NUM_RECYCLES_FOR_INFER,
            enable_cyclic_offset = True,
            return_embeddings=SAVE_EMBEDDINGS,

        ),
        device=device,
        model_dir=Path(model_dir),
    )

    return model_runner


def load_base_input(json_path: Path) -> Input | None:
    if json_path.exists():
        with open(json_path, "r") as f:
            json_str = f.read()
        try:
            fold_input = Input.from_json(json_str, json_path)
            return fold_input
        except JSONDecodeError as e:
            logger.warning(f"bad json {json_path}")
    return None


# 构建好受体部分的输入
def make_base_input(
    task_id: str,
    sequences: list[str] = [],
    types: list[int] = [],
    save_data: bool = True,
    save_dir: Path | None = None,
) -> Input:
    """
    Create base input for inference.
    """
    data_pipeline_config = mock_data_pipeline_config()
    data_pipeline = DataPipeline(data_pipeline_config=data_pipeline_config)
    chains = []
    if len(types) == 0:
        types = [1] * len(sequences)
    else:
        assert len(sequences) == len(
            types
        ), "Sequences and types must have the same length."
    for i, seq in enumerate(sequences):
        chain_type = ChainType(types[i])
        if chain_type == ChainType.Ligand:
            chains.append((mock_sequence_id(i), chain_type, [seq]))
            continue

        chains.append((mock_sequence_id(i), chain_type, seq))
    receptor_input = mock_peptiede_af3_input(task_id, chains, {}, [])
    processed_receptor_input = data_pipeline.process(receptor_input)
    if save_data and save_dir is not None:
        write_fold_input_json(processed_receptor_input, save_dir)

    return processed_receptor_input


# 构建配体加受体的输入


def appand_peptide_to_receptor(
    receptor_input: Input,
    peptide_sequence: str,
    bonds: list[tuple[tuple[int, str], tuple[int, str]]] = [],
    modifications: list[ModifiedResidueId] = [],
    ligand_bonds: list[tuple[tuple[int, str], tuple[int, str]]] = [],
) -> tuple[Input, str]:
    """
    Appends a peptide to a receptor input.
    """
    chains_num = len(receptor_input.chains)
    chains = list(receptor_input.chains)
    new_receptor = copy.deepcopy(receptor_input)
    ptms = []
    for ptm in modifications:
        ptms.append((ptm[1], int(ptm[0])))
    intact_bonds = []
    peptide_chain_id = mock_sequence_id(chains_num)
    for bond in bonds:
        intact_bonds.append(
            (
                (peptide_chain_id, bond[0][0] + 1, bond[0][1]),
                (peptide_chain_id, bond[1][0] + 1, bond[1][1]),
            )
        )
    peptide_chain = mock_protein_chain(
        sequence=peptide_sequence,
        sequence_id=peptide_chain_id,
        chain_type=ChainType.Protein,
        smiles=None,
        ptms=ptms,
    )
    peptide_chain._paired_msa = f">query\n{peptide_sequence}\n"
    peptide_chain._unpaired_msa = f">query\n{peptide_sequence}\n"
    peptide_chain._templates = tuple([])
    peptide_chain._use_msa = False
    peptide_chain._use_templates = False
    chains.append(peptide_chain)
    new_receptor.chains = tuple(chains)
    if new_receptor.bonded_atom_pairs is None:
        new_receptor.bonded_atom_pairs = intact_bonds + ligand_bonds
    else:
        new_receptor.bonded_atom_pairs = tuple(
            list(new_receptor.bonded_atom_pairs) + intact_bonds + ligand_bonds
        )
    return new_receptor, peptide_chain_id


def get_af3_prediction(
    receptor_input: Input,
    peptide_sequence: str,
    model_runner: ModelRunner,
    output_dir: Path,
    bonds: list[tuple[tuple[int, str], tuple[int, str]]] = [],
    modifications: list[ModifiedResidueId] = [],
    ligand_bonds: list[tuple[tuple[int, str], tuple[int, str]]] = [],
) -> str:
    """
    Get prediction from AlphaFold3 model.
    """
    logger.disable("af_finetune.utils.infer_utils")
    logger.disable("af_finetune.utils.data_utils")
    logger.disable("alphafold3.model.pipeline")
    logger.disable("alphafold3.model.features")

    new_receptor_input, peptide_chain_id = appand_peptide_to_receptor(
        receptor_input,
        peptide_sequence,
        bonds,
        modifications,
        ligand_bonds=ligand_bonds,
    )
    process_fold_input(
        new_receptor_input,
        data_pipeline_config=None,
        model_runner=model_runner,
        output_dir=output_dir,
        buckets=BUCKETS,
        save_data=False,
    )
    return peptide_chain_id


def convert_cif_to_pdb(cif_file: str) -> Structure | None:
    """
    Convert a CIF file to PDB format using Biopython.
    """
    parser = MMCIFParser(QUIET=True)
    s = parser.get_structure("structure_cif", cif_file)
    io = PDBIO()
    io.set_structure(s)
    pdb_path = Path(cif_file).with_suffix(".pdb")
    io.save(str(pdb_path))
    if pdb_path.exists():
        return s[0]
    return None


# def linearscore(
#     receptor_sequence: str,
#     pdb_path: str,
#     peptide_sequences: List,
#     model_runner: ModelRunner,
#     chain_id = "",
#     keep_temp: bool = False,
    
# ):

#     pdb_id = Path(pdb_path).stem[:4]
#     task_tag = pdb_id
#     receptor_data_path = Path(
#         f"/home/fuxin/lab/css/inputjsonAF3/{pdb_id}/{pdb_id}_data.json"
#     )
#     if receptor_data_path.exists():
#         receptor_input = load_base_input(receptor_data_path)
#     else:
#         if receptor_sequence:
#             receptor_seq = [receptor_sequence]
#         else:
#             receptor_seq = [extract_sequence_from_pdb(pdb_path, "B")]

#         receptor_input = make_base_input(
#             task_tag, receptor_seq, [1], True, receptor_data_path.parent
#         )

#     results = []
#     target_path = Path(f"/home/fuxin/lab/css/resultaf3/{pdb_id}")

#     for peptide_sequence in peptide_sequences:
#         output_dir = target_path / f"{peptide_sequence}"
#         output_dir.mkdir(parents=True, exist_ok=True)

#         try:

#             peptide_chain_id = get_af3_prediction(
#                 receptor_input,
#                 peptide_sequence,
#                 model_runner,
#                 output_dir,
#             )

#             cif_file = output_dir / f"{pdb_id}_model.cif"
#             predict_structure = convert_cif_to_pdb(cif_file)

#             summary_confidences_json_path = (
#                 output_dir / f"{pdb_id}_summary_confidences.json"
#             )
#             confidences_json_path = output_dir / f"{pdb_id}_confidences.json"

#             iptm, plddt, ipae = get_confidences(
#                 summary_confidences_json_path, confidences_json_path, peptide_chain_id
#             )

#             results.append((iptm, plddt, ipae))
#             if  plddt >= 70 or iptm > 0.8:
#                 with open("/home/fuxin/lab/css/high_plddt.txt", "a") as f:
#                     f.write(f"peptide: {peptide_sequence}, plddt: {plddt}, iptm: {iptm}, ipae: {ipae}\n") 

#         except Exception as e:
#             print(f"Error processing {peptide_sequence}: {e}")
#             results.append((None, None, None))

#         finally:
#             if not keep_temp and output_dir.exists():
#                 shutil.rmtree(output_dir, ignore_errors=True)

#     return results


def cyclicscore(
    receptor_sequence: str,
    pdb_path: str,
    peptide_sequences: List,
    model_runner: ModelRunner,
    chain_id = "",
    keep_temp: bool = False,
):

    
    
    
    pdb_id = Path(pdb_path).stem[:4]
    task_tag = pdb_id
    receptor_data_path = Path(
        f"/home/fuxin/lab/css/inputjsonAF3/{pdb_id}/{pdb_id}_data.json"
    )
    if receptor_data_path.exists():
        receptor_input = load_base_input(receptor_data_path)
    else:
        if receptor_sequence:
            receptor_seq = [receptor_sequence]
        else:
            receptor_seq = [extract_sequence_from_pdb(pdb_path, chain_id)]

        receptor_input = make_base_input(
            task_tag, receptor_seq, [1], True, receptor_data_path.parent
        )

    results = []
    target_path = Path(f"/home/fuxin/lab/css/resultaf3/{pdb_id}")

    for peptide_sequence in peptide_sequences:
        output_dir = target_path / f"{peptide_sequence}"
        output_dir.mkdir(parents=True, exist_ok=True)
        bonds = [((0, "N"), ((len(peptide_sequence) - 1, "C")))]
        # print(bonds)

        try:

            peptide_chain_id = get_af3_prediction(
                receptor_input, peptide_sequence, model_runner, output_dir, bonds
            )

            cif_file = output_dir / f"{pdb_id}_model.cif"
            predict_structure = convert_cif_to_pdb(cif_file)

            summary_confidences_json_path = (
                output_dir / f"{pdb_id}_summary_confidences.json"
            )
            confidences_json_path = output_dir / f"{pdb_id}_confidences.json"

            iptm, plddt, ipae = get_confidences(
                summary_confidences_json_path, confidences_json_path, peptide_chain_id
            )
            # score = round((plddt / 100 + iptm) / 2, 2)
            score = iptm
            results.append((iptm, plddt, ipae))
            
            with open("/home/fuxin/lab/css/high_plddt.txt", "a") as f:
                f.write(f"peptide: {peptide_sequence}, plddt: {plddt}, iptm: {iptm}, ipae: {ipae}\n") 

        except Exception as e:
            print(f"Error processing {peptide_sequence}: {e}")
            results.append((None, None, None))

        finally:
            if not keep_temp and output_dir.exists():
                shutil.rmtree(output_dir, ignore_errors=True)
        

    return results,score



def txt_to_list(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                # 读取所有行并去除每行末尾的换行符
                lines = [line.strip() for line in file.readlines()]
                return lines
        except FileNotFoundError:
            print(f"错误: 找不到文件 '{file_path}'")
        except IOError as e:
            print(f"错误: 读取文件时发生IO错误 - {e}")
        except Exception as e:
            print(f"错误: 发生意外错误 - {e}")
        return None




if __name__ == "__main__":
    
    # file_path= "/home/fuxin/lab/css/pep.txt"
    # peptide_sequences = txt_to_list(file_path)
    peptide_sequences = ["ALPGFG"]

    print(len(peptide_sequences))

    pdb_path = "/home/fuxin/lab/css/Dakerpdb/1osv.pdb"
    chain_id = "A"

    model_runner = make_model_runner(device_index=0, model_dir="/data/soft/AF3-Model/", num_samples=1)

    

    results ,s = cyclicscore("", pdb_path, peptide_sequences, model_runner, chain_id,keep_temp=True)

    print(results,s)
    

    for seq, (iptm, plddt, ipae) in zip(peptide_sequences, results):
        print(f"Results for peptide: {seq}")
        print(f"  ipTM:       {iptm}")
        print(f"  pLDDT:      {plddt}")
        print(f"  iPAE:       {ipae}")
    
    # with open('peptide_results.csv', 'w', newline='') as csvfile:
    # # 定义CSV字段名
    #     fieldnames = ['sequence', 'iptm', 'plddt', 'ipae']
        
    #     # 创建CSV写入器
    #     writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
    #     # 写入表头
    #     writer.writeheader()
        
    #     # 处理每个肽段的结果
    #     for seq, (iptm, plddt, ipae) in zip(peptide_sequences, results):
    #         print(f"Results for peptide: {seq}")
    #         print(f"  ipTM:       {iptm}")
    #         print(f"  pLDDT:      {plddt}")
    #         print(f"  iPAE:       {ipae}")
            
    #         # 将数据写入CSV文件
    #         writer.writerow({
    #             'sequence': seq,
    #             'iptm': iptm,
    #             'plddt': plddt,
    #             'ipae': ipae
    #         })
