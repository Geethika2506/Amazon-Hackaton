import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from io import BytesIO
import os
from tqdm import tqdm
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ============================================================================
# CONFIGURATION - ADJUST THESE FOR YOUR NEEDS
# ============================================================================
MAX_WORKERS = 40  # 40 parallel downloads (optimal for most connections)
TIMEOUT = 15
OUTPUT_FOLDER = 'images'
RESIZE = True  # HIGHLY RECOMMENDED for 150k images
TARGET_SIZE = (224, 224)  # Standard ML size
BATCH_SIZE = 10000  # Process in batches to save progress
SKIP_EXISTING = True  # Skip already downloaded images

# Create output folder
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================================
# SESSION WITH CONNECTION POOLING (CRITICAL FOR SPEED)
# ============================================================================
def create_session():
    """Create session with retry logic and connection pooling"""
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=0.3,
        status_forcelist=[429, 500, 502, 503, 504]
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=100,
        pool_maxsize=100
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

# Global session (reused across all downloads)
session = create_session()

def download_single_image(args):
    """Download and optionally resize a single image"""
    idx, url, sample_id, output_folder = args
    
    filename = f"{output_folder}/{sample_id}.jpg"
    
    # Skip if already exists
    if SKIP_EXISTING and os.path.exists(filename):
        return sample_id, 'skipped', filename
    
    try:
        # Download with session reuse
        response = session.get(url, timeout=TIMEOUT, stream=True)
        if response.status_code != 200:
            return sample_id, 'failed', f'HTTP {response.status_code}'
        
        # Open image
        img = Image.open(BytesIO(response.content))
        
        # Resize (CRITICAL for 150k images - saves 90% disk space)
        if RESIZE:
            img = img.convert('RGB')
            img = img.resize(TARGET_SIZE, Image.LANCZOS)
        
        # Save with compression
        img.save(filename, 'JPEG', quality=85, optimize=True)
        
        return sample_id, 'success', filename
        
    except requests.Timeout:
        return sample_id, 'failed', 'Timeout'
    except Exception as e:
        return sample_id, 'failed', str(e)[:50]

def download_batch(df, batch_num, total_batches, output_folder):
    """Download a batch of images"""
    print(f"\n{'='*70}")
    print(f"BATCH {batch_num}/{total_batches} - {len(df):,} images")
    print(f"{'='*70}")
    
    # Prepare arguments with output folder
    download_args = [
        (idx, row['image_link'], row['sample_id'], output_folder) 
        for idx, row in df.iterrows()
    ]
    
    # Track results
    results = {'success': 0, 'failed': 0, 'skipped': 0, 'errors': []}
    start_time = time.time()
    
    # Download with progress bar
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(download_single_image, arg): arg for arg in download_args}
        
        with tqdm(total=len(download_args), desc=f"Batch {batch_num}") as pbar:
            for future in as_completed(futures):
                sample_id, status, info = future.result()
                
                if status == 'success':
                    results['success'] += 1
                elif status == 'skipped':
                    results['skipped'] += 1
                else:
                    results['failed'] += 1
                    results['errors'].append((sample_id, info))
                
                pbar.update(1)
                pbar.set_postfix({
                    'OK': results['success'],
                    'Skip': results['skipped'],
                    'Fail': results['failed']
                })
    
    # Batch summary
    elapsed = time.time() - start_time
    speed = len(df) / elapsed if elapsed > 0 else 0
    
    print(f"✓ Success: {results['success']:,}")
    print(f"⊙ Skipped: {results['skipped']:,}")
    print(f"✗ Failed: {results['failed']:,}")
    print(f"⏱ Time: {elapsed:.1f}s ({speed:.1f} img/sec)")
    
    return results

def download_all_images(df, output_folder, dataset_name=''):
    """Download all images in batches with progress tracking"""
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    total_images = len(df)
    num_batches = (total_images + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f"\n{'#'*70}")
    print(f"# DOWNLOADING {total_images:,} IMAGES - {dataset_name}")
    print(f"# Output folder: {output_folder}")
    print(f"# Batches: {num_batches} × {BATCH_SIZE:,} images")
    print(f"# Workers: {MAX_WORKERS} parallel")
    print(f"# Resize: {TARGET_SIZE if RESIZE else 'No (full size)'}")
    print(f"# Skip existing: {SKIP_EXISTING}")
    print(f"{'#'*70}\n")
    
    overall_start = time.time()
    all_results = {'success': 0, 'failed': 0, 'skipped': 0, 'errors': []}
    
    # Process in batches
    for i in range(num_batches):
        start_idx = i * BATCH_SIZE
        end_idx = min((i + 1) * BATCH_SIZE, total_images)
        batch_df = df.iloc[start_idx:end_idx]
        
        batch_results = download_batch(batch_df, i + 1, num_batches, output_folder)
        
        # Accumulate results
        all_results['success'] += batch_results['success']
        all_results['failed'] += batch_results['failed']
        all_results['skipped'] += batch_results['skipped']
        all_results['errors'].extend(batch_results['errors'])
        
        # Save progress after each batch
        if batch_results['errors']:
            error_df = pd.DataFrame(all_results['errors'], columns=['sample_id', 'error'])
            error_df.to_csv(f'errors_{dataset_name}.csv', index=False)
    
    # Final summary
    total_time = time.time() - overall_start
    overall_speed = total_images / total_time if total_time > 0 else 0
    
    print(f"\n{'#'*70}")
    print(f"# FINAL SUMMARY - {dataset_name}")
    print(f"{'#'*70}")
    print(f"✓ Successfully downloaded: {all_results['success']:,}")
    print(f"⊙ Already existed (skipped): {all_results['skipped']:,}")
    print(f"✗ Failed: {all_results['failed']:,}")
    print(f"⏱ Total time: {total_time/60:.1f} minutes")
    print(f"🚀 Average speed: {overall_speed:.1f} images/second")
    print(f"{'#'*70}\n")
    
    if all_results['errors']:
        print(f"⚠ Error log: errors_{dataset_name}.csv ({len(all_results['errors'])} errors)")
    
    return all_results

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    
    # ========================================================================
    # PATHS - MATCHING YOUR PROJECT STRUCTURE
    # ========================================================================
    DATASET_FOLDER = './dataset/'
    TRAIN_CSV = os.path.join(DATASET_FOLDER, 'train.csv')
    TEST_CSV = os.path.join(DATASET_FOLDER, 'test.csv')
    
    # Output folders (matching your structure)
    OUTPUT_FOLDER_TRAIN = './downloaded_images/'
    OUTPUT_FOLDER_TEST = './downloaded_images_test/'
    
    # Check if files exist
    if not os.path.exists(TRAIN_CSV):
        print(f"❌ ERROR: Cannot find '{TRAIN_CSV}'")
        print(f"📁 Current directory: {os.getcwd()}")
        print(f"\n⚠ Please check your paths")
        exit(1)
    
    print("Loading datasets...")
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    print(f"Train: {len(train_df):,} images")
    print(f"Test: {len(test_df):,} images")
    print(f"Total: {len(train_df) + len(test_df):,} images")
    
    # Download train images
    train_results = download_all_images(train_df, OUTPUT_FOLDER_TRAIN, 'train')
    
    # Download test images
    test_results = download_all_images(test_df, OUTPUT_FOLDER_TEST, 'test')
    
    print("\n🎉 ALL DOWNLOADS COMPLETE!")
    print(f"📁 Train images: {OUTPUT_FOLDER_TRAIN}")
    print(f"📁 Test images: {OUTPUT_FOLDER_TEST}")
    
    # ========================================================================
    # QUICK TEST MODE (UNCOMMENT TO TEST FIRST - RECOMMENDED!)
    # ========================================================================
    # print("\n⚠ TESTING MODE - First 500 images only")
    # test_subset = train_df.head(500)
    # download_all_images(test_subset, OUTPUT_FOLDER_TRAIN, 'test')
    
    # ========================================================================
    # RESUME FAILED DOWNLOADS
    # ========================================================================
    # error_df = pd.read_csv('errors_train.csv')
    # failed_ids = error_df['sample_id'].values
    # retry_df = train_df[train_df['sample_id'].isin(failed_ids)]
    # print(f"\nRetrying {len(retry_df):,} failed downloads...")
    # download_all_images(retry_df, OUTPUT_FOLDER_TRAIN, 'retry')