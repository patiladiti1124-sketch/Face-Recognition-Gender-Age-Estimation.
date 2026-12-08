"""Train the multi-task age/gender CNN."""
import argparse
from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split
from prepare_data import load_utkface_dataset
from model import build_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/UTKFace")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--model_out", default="artifacts/age_gender_model.keras")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    images, ages, genders = load_utkface_dataset(args.data_dir)
    train_idx, val_idx = train_test_split(
        list(range(len(images))), test_size=0.2, random_state=42
    )
    x_train, x_val = images[train_idx], images[val_idx]
    y_train = {"age": ages[train_idx], "gender": genders[train_idx]}
    y_val = {"age": ages[val_idx], "gender": genders[val_idx]}

    model = build_model()
    model.summary()
    callbacks = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )]
    model.fit(x_train, y_train, validation_data=(x_val, y_val),
              epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks)

    output_path = Path(args.model_out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    print(f"Saved trained model to: {output_path}")

if __name__ == "__main__":
    main()
