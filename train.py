from rfdetr import RFDETRBase

model: RFDETRBase = RFDETRBase()

model.train(
    dataset_dir="./training_dataset/foam",
    epochs=30,
    batch_size=2,
    lr=5e-5,
)