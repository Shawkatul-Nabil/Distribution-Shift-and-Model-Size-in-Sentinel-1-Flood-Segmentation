D:\sen1floods11\v1.1\
├── data\
│   ├── flood_events\
│   │   ├── HandLabeled\
│   │   │   ├── S1Hand\             446  radar input        ✅ use
│   │   │   ├── LabelHand\          446  hand labels        ✅ use
│   │   │   ├── S2Hand\             446  optical
│   │   │   ├── S1OtsuLabelHand\    446  automatic masks
│   │   │   └── JRCWaterHand\       446  permanent water
│   │   └── WeaklyLabeled\
│   │       ├── S1Weak\            4384  radar input        ✅ use
│   │       ├── S2IndexLabelWeak\  4385  files, 4384 .tif   ✅ use
│   │       ├── S1OtsuLabelWeak\   4384  alternative labels
│   │       └── S2Weak\            4384  optical
│   └── perm_water\
│       ├── S1Perm\                 814
│       └── JRCPerm\                814
├── splits\
│   ├── flood_handlabeled\
│   │   ├── flood_train_data.csv    252
│   │   ├── flood_valid_data.csv     89
│   │   ├── flood_test_data.csv      90
│   │   └── flood_bolivia_data.csv   15
│   └── perm_water\                 (4 files)
├── catalog\                        JSON metadata
├── checkpoints\                    (4 files)
├── weak_train_S2IndexLabelWeak.csv 4066  ✅ new
├── check_data.py
└── check_weak.py