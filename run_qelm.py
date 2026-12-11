"""run_qelm.py -- qelm 命令行启动器 (vendor python 隔离模式, 显式插 sys.path).

用法: python run_qelm.py [--quick]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qelm import experiments

if __name__ == "__main__":
    sys.exit(experiments.main(sys.argv[1:]))
