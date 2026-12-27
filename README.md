# TA-Rec

CUDA required. Data files are included in `data/{yc,ks,zhihu}/`.

```bash
pip install -r requirements.txt
python run.py --dataset YooChoose --seed 100
for seed in 100 101 102 103 104; do python run.py --dataset KuaiRec --seed "$seed"; done
python run.py --dataset Zhihu --seed 100
```
