import subprocess
from pathlib import Path


def main(input_dir):
    for case in Path(input_dir).iterdir():
        if case.is_dir():
            print(f"Processing case: {case.name}")
            command = [
                'hd-bet',                         # 确保 hd-bet 已加入环境变量，或用完整路径
                '-i', str(case),                # 输入图像
                '-o', str(case).replace("Original", "BET"),  # 输出目录
            ]
            subprocess.run(command, check=True)
            # 这里可以添加对每个病例的处理逻辑
            # 例如，调用其他函数或脚本进行处理
            # process_case(case)
        else:
            print(f"Skipping non-directory item: {case.name}")


if __name__ == "__main__":
    main("/homes/dxli/Data/qBrain/Original/SIEMENS_New")
