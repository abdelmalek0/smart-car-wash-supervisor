from rfdetr import RFDETRSmall

model = RFDETRSmall()

model.train(
    dataset_dir="./training_dataset/door",
    epochs=20,
    batch_size=2,
    lr=5e-5,
)