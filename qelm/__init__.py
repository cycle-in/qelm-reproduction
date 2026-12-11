"""qelm -- QELM 量子储备池复刻包 (arXiv:2603.13005).

分层:
    reservoir   kicked-Ising 储备池 (Bell 环形初态, 砖墙块, 6N 观测量)
    tasks       NARMA-n / 滚动窗口 / 岭回归读出 / 局部特征任务 (V h = beta^2 G h)
    experiments 集中效应 / NARMA 曲线 / 特征任务排序 / 多目标 Pareto (CLI)

运行方式 (工作区根目录, 经 run_qelm.py 启动器):
    python run_qelm.py [--quick]
"""
