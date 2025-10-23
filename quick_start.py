# quick_start.py
import os
import shutil


def setup_directories():
    """Setup the directory structure for raw data"""
    directories = [
        'data/trigger',
        'data/non_trigger',
        'models'
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created: {directory}")

    print("\n📁 DIRECTORY STRUCTURE READY!")
    print("   Please place your files:")
    print("   - Trigger audio files in: data/trigger/")
    print("   - Non-trigger audio files in: data/non_trigger/")
    print("\n   Then run: python main_raw_data_training.py")


def check_data():
    """Check if data is properly organized"""
    trigger_files = os.listdir('data/trigger') if os.path.exists('data/trigger') else []
    non_trigger_files = os.listdir('data/non_trigger') if os.path.exists('data/non_trigger') else []

    print("🔍 CHECKING DATA:")
    print(f"   Trigger files: {len(trigger_files)}")
    print(f"   Non-trigger files: {len(non_trigger_files)}")

    if trigger_files:
        print(f"   Example trigger files: {trigger_files[:3]}")
    if non_trigger_files:
        print(f"   Example non-trigger files: {non_trigger_files[:3]}")

    if len(trigger_files) >= 10 and len(non_trigger_files) >= 10:
        print("✅ Data looks good! Ready for training.")
        return True
    else:
        print("⚠️  Need at least 10 files in each category for good results.")
        return False


if __name__ == "__main__":
    print("🚀 TRIGGER WORD DETECTION - QUICK START")
    setup_directories()
    check_data()