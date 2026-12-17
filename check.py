import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

# --- 1. SET PATHS ---
BASE_PATH = "data"
TEST_DIR = os.path.join(BASE_PATH, 'test', 'test') 
SUBMISSION_CSV = os.path.join(BASE_PATH, 'submission_densenet121_cbam.csv')


print("⚙️ Loading predictions...")
try:
    df = pd.read_csv(SUBMISSION_CSV)
except FileNotFoundError:
    print(f"❌ Could not find {SUBMISSION_CSV}. Please run the prediction script first.")
    exit()

print(f"Total Predictions: {len(df)}")
print("\n--- Class Distribution ---")
print(df['Label'].value_counts())

print("\n--- Percentage Distribution ---")
print(df['Label'].value_counts(normalize=True) * 100)

# --- 2. SELECT 20 RANDOM SAMPLES ---
sample_df = df.sample(n=20, random_state=np.random.randint(0, 10000))

# --- 3. INTERACTIVE GRADING LOOP ---
print("\n🎮 Starting Interactive Grading Mode...")
print("Type 'y' for Correct or 'n' for Incorrect.")

correct_count = 0
total_images = len(sample_df)
mistakes = [] # To keep track of filenames it got wrong

for i, (index, row) in enumerate(sample_df.iterrows(), 1):
    clean_id = str(row['ID']).strip()
    filename = f"{clean_id}.jpg"
    predicted_label = row['Label']
    img_path = os.path.join(TEST_DIR, filename)
    
    # PRINT FILENAME TO TERMINAL
    print(f"\n🖼️ Analyzing Image {i}/{total_images}: {filename}")
    
    try:
        img = mpimg.imread(img_path)
        
        plt.figure(figsize=(6, 6))
        if len(img.shape) == 2:
            plt.imshow(img, cmap='gray')
        else:
            plt.imshow(img)
            
        plt.title(f"FILE: {filename}\nGUESS: {predicted_label.upper()}", fontweight='bold')
        plt.axis('off')
        
        plt.draw()
        plt.pause(0.1) 
        
        while True:
            answer = input(f"   > Is '{predicted_label.upper()}' correct? (y/n): ").strip().lower()
            if answer in ['y', 'n']:
                break
        
        if answer == 'y':
            correct_count += 1
        else:
            mistakes.append((filename, predicted_label))
            
        plt.close()
        
    except FileNotFoundError:
        print(f"⚠️ Skipping missing file: {filename}")
        total_images -= 1

# --- 4. FINAL SCORE & LOG ---
if total_images > 0:
    accuracy = (correct_count / total_images) * 100
    print("\n" + "="*45)
    print("🎯 FINAL HUMAN-VERIFIED SCORE")
    print("="*45)
    print(f"Verified Accuracy: {accuracy:.2f}%")
    
    if mistakes:
        print("\n❌ MISTAKE LOG (Check these images later):")
        for file, guess in mistakes:
            print(f"  - {file} (Model guessed: {guess})")
    else:
        print("\n🔥 Perfect Run! No mistakes found in this sample.")
    print("="*45)