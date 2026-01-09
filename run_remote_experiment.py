import subprocess
import sys

REMOTE = "root@connect.westc.gpuhub.com"
PORT = 23805
REMOTE_PROJECT = "/root/autodl-tmp/lora-cloud-project/cloud_worker"

EXP_NAME = sys.argv[1]  # e.g. exp01.yaml
DATA_NAME= sys.argv[2]  # e.g. train.json
def run(cmd):
    print(">>", cmd)
    subprocess.run(cmd, shell=True, check=True)

# 1. 上传配置文件
run(f"scp -P {PORT} experiments/{EXP_NAME} {REMOTE}:{REMOTE_PROJECT}/config/active.yaml")

# 2. 上传数据
run(f"scp -P {PORT} data/{DATA_NAME} {REMOTE}:{REMOTE_PROJECT}/data/train.json")

# 3. 启动云端训练
run(f'ssh -p {PORT} {REMOTE} "bash {REMOTE_PROJECT}/train_lora.sh"')

# 4. 下载 LoRA 结果
local_output_dir = f"./outputs/{EXP_NAME.replace('.yaml','')}"
# 确保本地目录存在
run(f"mkdir -p {local_output_dir}")

# 核心：下载adapter_config.json 和 adapter_model.safetensors
try:
    # 下载配置文件
    run(
        f"scp -P {PORT} {REMOTE}:{REMOTE_PROJECT}/outputs/lora_adapter/adapter_config.json "
        f"{local_output_dir}/"
    )
    # 下载权重文件（safetensors格式）
    run(
        f"scp -P {PORT} {REMOTE}:{REMOTE_PROJECT}/outputs/lora_adapter/adapter_model.safetensors "
        f"{local_output_dir}/"
    )
    print(f"\n✅ 下载完成！")
    print(f"📁 本地保存路径：{local_output_dir}")
    print(f"📄 下载的文件：")
    print(f"   - adapter_config.json（LoRA配置）")
    print(f"   - adapter_model.safetensors（LoRA权重）")
except subprocess.CalledProcessError as e:
    print(f"\n❌ 下载失败：{e}")
    print("请检查：")
    print(f"  1. 远程路径 {REMOTE_PROJECT}/outputs/lora_adapter/ 是否存在这两个文件")
    print(f"  2. 远程服务器的端口 {PORT} 和账号是否正确")
    sys.exit(1)
