"""run_hw.py -- 真机采集启动器 (QELM).

用法:
    python run_hw.py qelm 4,8 20 4000 WK_C180_2      # 真机采集
    python run_hw.py qelm 4,8 20 4000 WK_C180_2 --dry-run   # 云端模拟器干跑(零额度)

API key: 环境变量 QPANDA_API_KEY, 或把 key 放到 qml_hl/wukong_key.txt /
qcloud_key.txt (client.load_key 的搜索路径)。key 绝不进代码、不进仓库。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    rest = sys.argv[2:]
    if cmd == "qelm":
        from hw import qelm_jobs
        return qelm_jobs.main(rest)
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
