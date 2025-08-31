import os
from icrawler.builtin import BingImageCrawler

# Updated list of cricketers (corrected "Mitchell Starc")
players = [
    "virat kohli",
    "ms dhoni",
    "rishabh pant",
    "ben stokes",
    "mitchell starc",  # ✅ Corrected spelling
    "pat cummins"
]

# Base dataset directory
base_dir = "dataset"
os.makedirs(base_dir, exist_ok=True)

# Number of images to download per player
images_per_player = 10

for player in players:
    folder_name = player.lower().replace(" ", "_")
    player_folder = os.path.join(base_dir, folder_name)
    os.makedirs(player_folder, exist_ok=True)

    print(f"📥 Downloading images for: {player}")
    
    crawler = BingImageCrawler(storage={"root_dir": player_folder})
    crawler.crawl(
        keyword=player + " face", 
        max_num=images_per_player,
        file_idx_offset=0
    )

print("\n✅ All player images downloaded successfully.")
