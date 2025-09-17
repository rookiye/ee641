Yi Fan
fanyi@usc.edu
ID: 8420829387

Instruction on Problem 1:
cd problem1 (suppose we put the dataset& code in the same foler)

train.py
evaluate.py

Problem 2:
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

# ablation study
python baseline.py --task ablation --model heatmap --epochs 8 --plot