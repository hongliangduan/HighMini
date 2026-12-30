import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
import importlib.util
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
import sys

def load_module_from_local(path):
    module_name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module



# 1) Download and load model.py and config.py dynamically.
model_module = load_module_from_local("/home/fuxin/lab/css/pepbert/model.py")
config_module = load_module_from_local("/home/fuxin/lab/css/pepbert/config.py")
build_transformer = model_module.build_transformer
get_config = config_module.get_config

# 2) Download tokenizer.json and load the tokenizer.

tokenizer = Tokenizer.from_file("/home/fuxin/lab/css/pepbert/tokenizer.json")

# 3) Download model weights (tmodel_16.pt).
weights_path = "/home/fuxin/lab/css/pepbert/tmodel_16.pt"

# 4) Initialize the model structure and load the weights.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = get_config()
model = build_transformer(
    src_vocab_size=tokenizer.get_vocab_size(),
    src_seq_len=config["seq_len"],
    d_model=config["d_model"]
)
state = torch.load(weights_path, map_location=torch.device(device))
model.load_state_dict(state["model_state_dict"])
model.eval()

def get_emb(sequence):
    
    encoded_ids = (
        [tokenizer.token_to_id("[SOS]")]
        + tokenizer.encode(sequence).ids
        + [tokenizer.token_to_id("[EOS]")]
    )
    input_ids = torch.tensor([encoded_ids], dtype=torch.int64)

    with torch.no_grad():
        encoder_mask = torch.ones((1, 1, 1, input_ids.size(1)), dtype=torch.int64)
        emb = model.encode(input_ids, encoder_mask)
        emb_no_first_last = emb[:, 1:-1, :]
        pep = emb_no_first_last #酰胺键

        # pep = emb_no_first_last[:, 1:-1, :] #二硫键
        # print(pep.shape)

        pepfeature = pep.squeeze(0).numpy()
        
    return   pepfeature



if __name__ == "__main__": 
    sequence = "CAHNTYC"
    pepfeature = get_emb(sequence)
    print(pepfeature)
