"""run_tests.py -- QELM 单元测试入口.

运行: python run_tests.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qelm.tests import test_reservoir, test_tasks
from qelm.tests.util import FAILURES


def main() -> int:
    print("[qelm] test_reservoir")
    rc = test_reservoir.main()
    print("\n[qelm] test_tasks")
    rc |= test_tasks.main()
    print("\n======== 全部测试汇总 ========")
    if FAILURES:
        print(f"失败 {len(FAILURES)} 项: {FAILURES}")
        return 1
    print("全部通过")
    return rc


if __name__ == "__main__":
    sys.exit(main())
