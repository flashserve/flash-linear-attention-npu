"""运行典型 Recurrent Commit 的全 BF16 用例，以 CUDA 写回值为标杆。"""

from typical_case import main


if __name__ == "__main__":
    raise SystemExit(main("bfloat16"))
