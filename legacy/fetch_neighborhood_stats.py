import pandas as pd
import time
import random
import os
from playwright.sync_api import sync_playwright
from playwright_stealth import stealth_sync

def get_walk_score(page, address):
    """
    Fetches Walk Score and Transit Score from walkscore.com using a direct search URL.
    """
    try:
        # Format address for URL: e.g., "410 Olive St, Ypsilanti, MI" -> "410-Olive-St-Ypsilanti-MI"
        formatted_addr = address.replace(",", "").replace(" ", "-")
        url = f"https://www.walkscore.com/score/{formatted_addr}"
        
        print(f"  Visiting: {url}...")
        page.goto(url, wait_until="domcontentloaded")
        
        # Give it a moment to load dynamic scores
        time.sleep(5)
        
        walk_score = "N/A"
        transit_score = "N/A"
        
        # Look for scores in images (most reliable)
        images = page.locator("img").all()
        for img in images:
            alt = img.get_attribute("alt")
            if alt:
                if "Walk Score of" in alt:
                    walk_score = alt.split("of")[-1].strip()
                elif "Transit Score of" in alt:
                    transit_score = alt.split("of")[-1].strip()
        
        # Fallback to specifically looking for the banner content
        if walk_score == "N/A":
            banner = page.locator(".score-banner-text").text_content() if page.locator(".score-banner-text").count() > 0 else ""
            if "Walk Score" in banner:
                 # Extract digits
                 import re
                 match = re.search(r'\d+', banner)
                 if match: walk_score = match.group()

        return walk_score, transit_score
    except Exception as e:
        print(f"  Error fetching Walk Score: {e}")
        return "N/A", "N/A"

def get_zillow_schools(context, address):
    """
    Fetches school ratings from Zillow for a given address.
    Requires user interaction if CAPTCHA appears.
    """
    try:
        print(f"  Fetching Schools from Zillow for: {address}...")
        page = context.new_page()
        stealth_sync(context)
        
        # Search for address on Zillow
        search_url = f"https://www.zillow.com/homes/{address.replace(' ', '-')}_rb/"
        page.goto(search_url, wait_until="domcontentloaded")
        
        # Wait for potential CAPTCHA or page load
        time.sleep(3)
        
        # Look for the schools section
        # The selector might be brittle. Usually it's in a section with 'Schools' header.
        # We'll try to find any text that looks like a school rating (e.g., "7/10")
        
        schools_data = []
        try:
            # Scroll to ensure everything is loaded
            page.evaluate("window.scrollTo(0, document.body.scrollHeight/2)")
            time.sleep(2)
            
            # Look for GreatSchools ratings
            # Example: <span class="ds-education-school-rating">7</span>
            ratings = page.locator("[class*='SchoolRating'], [class*='school-rating']").all()
            for rating in ratings:
                val = rating.text_content().strip()
                if val.isdigit():
                    schools_data.append(int(val))
        except:
            pass
            
        page.close()
        
        if schools_data:
            avg_rating = sum(schools_data) / len(schools_data)
            return f"{avg_rating:.1f}/10"
        return "N/A"
    except Exception as e:
        print(f"  Error fetching Schools: {e}")
        try: page.close()
        except: pass
        return "N/A"

def get_neighborhood_stats(context, df):
    """
    Fetches stats for the center point of each neighborhood.
    """
    summary = df.groupby('Neighborhood').agg({
        'Latitude': 'mean',
        'Longitude': 'mean'
    }).reset_index()
    
    neighborhood_stats = {}
    page = context.new_page()
    stealth_sync(context)
    
    print(f"Fetching stats for {len(summary)} neighborhood centers...")
    
    for _, row in summary.iterrows():
        neigh = row['Neighborhood']
        print(f"  Processing {neigh}...")
        
        # Use the first listing's address in that neighborhood as a proxy
        sample_address = df[df['Neighborhood'] == neigh]['Address'].iloc[0]
        
        walk, transit = get_walk_score(page, sample_address + ", Ypsilanti, MI")
        
        neighborhood_stats[neigh] = {
            'Neighborhood Walk Score': walk,
            'Neighborhood Transit Score': transit,
            'Neighborhood School Quality': "N/A" # Skipping Zillow
        }
        
        time.sleep(random.uniform(5, 8))
        
    page.close()
    return neighborhood_stats

def main():
    input_csv = 'rentals_with_neighborhoods.csv'
    output_csv = 'rentals_with_stats.csv'
    
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return

    df = pd.read_csv(input_csv)
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(
            user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36'
        )
        
        # Option 1: Quick Mode - Stats by Neighborhood (8 requests)
        stats = get_neighborhood_stats(context, df)
        
        # Apply stats to the dataframe
        for neigh, data in stats.items():
            mask = df['Neighborhood'] == neigh
            df.loc[mask, 'Walk Score'] = data['Neighborhood Walk Score']
            df.loc[mask, 'Transit Score'] = data['Neighborhood Transit Score']
            df.loc[mask, 'School Quality'] = data['Neighborhood School Quality']
            
        browser.close()

    df.to_csv(output_csv, index=False)
    print(f"Final data saved to {output_csv}")
    
    # Print summary
    print("\nNeighborhood Stats Summary:")
    print(df.groupby('Neighborhood')[['Walk Score', 'Transit Score', 'School Quality']].first())

if __name__ == "__main__":
    main()
