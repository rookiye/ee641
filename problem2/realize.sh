# 
cd problem2
python train.py

# training curve
python evaluate.py --task curves

# PCK curve
python evaluate.py --task pck

# visualization
python evaluate.py --task samples --N 5

# failure cases
python baseline.py --task failures --limit 30
