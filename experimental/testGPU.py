import tensorflow as tf

print("🧠 TensorFlow version:", tf.__version__)
print("📦 Available devices:", tf.config.list_physical_devices())
print("⚡ GPUs:", tf.config.list_physical_devices('GPU'))

if tf.config.list_physical_devices('GPU'):
    print("✅ GPU is available and ready!")
else:
    print("❌ GPU not found.")
