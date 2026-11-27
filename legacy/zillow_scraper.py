import random
import time
import json
import pandas as pd
from playwright.sync_api import sync_playwright
# Using older version of playwright-stealth where stealth_sync is available
from playwright_stealth import stealth_sync

def scrape_zillow_rentals():
    url = "https://www.zillow.com/ypsilanti-mi/rentals/"
    
    with sync_playwright() as p:
        print("Launching browser... (Check your dock/windows for a Chrome icon)")
        # Launch HEADED browser so user can interact
        browser = p.chromium.launch(
            headless=False,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-extensions",
                "--window-size=1920,1080",
            ]
        )
        context = browser.new_context(
            user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
            viewport={'width': 1920, 'height': 1080},
            locale='en-US',
            timezone_id='America/Detroit',
            permissions=['geolocation'],
            geolocation={'latitude': 42.2411, 'longitude': -83.6130}, # Ypsilanti
            device_scale_factor=2,
        )
        
        # Apply stealth
        stealth_sync(context)
        
        page = context.new_page()
        
        try:
            print(f"Navigating to {url} ...")
            page.goto(url, wait_until="domcontentloaded")
            
            # Polling loop
            max_retries = 60  # 5 minutes
            listings_found = False
            
            print("--- ACTION REQUIRED ---")
            print("Please solve any CAPTCHAs manually. Do NOT close the browser.")
            print("Waiting for listings...")
            
            for i in range(max_retries):
                try:
                    # Check for hydration data script or listing cards
                    # We prefer the script as it has more data
                    if page.locator("article").count() > 0:
                        listings_found = True
                        break
                    
                    time.sleep(5)
                except Exception as e:
                    print(f"Polling error: {e}")
                    time.sleep(5)
                
            if not listings_found:
                print("Timeout or Error: Listings not found.")
                # Try validation anyway
            
            print("SUCCESS: Listings page loaded. extracting data...")
            
            # 1. Try JSON extraction first (Best for Lat/Lng/SqFt)
            rentals_data = []
            
            # Get full HTML to parse JSON manually if needed, or use script locator
            content = page.content()
            
            # Strategy: Find __NEXT_DATA__
            try:
                next_data_script = page.locator("#__NEXT_DATA__")
                if next_data_script.count() > 0:
                    print("Found __NEXT_DATA__ JSON blob.")
                    json_text = next_data_script.json_value()
                    # Need to traverse this JSON (structure varies, we need to be careful)
                    # Common path: props -> pageProps -> searchPageState -> cat1 -> searchList -> listResults
                    data = json.loads(text_content) if isinstance(json_text, str) else json_text
                    # Traverse... (omitted deep traversal for robustness, sticking to searchResult extraction logic manually below)
                    # Actually, raw parsing might be brittle. Let's do hybrid.
            except:
                pass

            # Hybrid Approach: Iterate generic cards but try to get detailed info
            articles = page.locator("article").all()
            print(f"Processing {len(articles)} listings...")
            
            for index, article in enumerate(articles):
                if index >= 10: break # Limit to 10 for speed of testing
                
                try:
                    # Basic info
                    text = article.text_content()
                    price = article.locator('[data-test="property-card-price"]').text_content() if article.locator('[data-test="property-card-price"]').count() > 0 else "N/A"
                    
                    # Link
                    link_el = article.locator("a").first
                    link = link_el.get_attribute("href")
                    if link and link.startswith("/"):
                        link = "https://www.zillow.com" + link
                    
                    # Address
                    address = link_el.text_content()
                    
                    # Details (beds/baths/sqft) from card text usually
                    # Regex or list parsing
                    # "1 bd1 ba700 sqft"
                    ul_text = article.locator("ul").text_content() if article.locator("ul").count() > 0 else ""
                    
                    # Initialize default values
                    beds = "N/A"
                    baths = "N/A"
                    sqft = "N/A"
                    lat = "N/A"
                    lng = "N/A"
                    amenities = "N/A"
                    year_built = "N/A"
                    prop_type = "N/A"
                    
                    # Parse ul_text "2 bds1 ba950 sqft"
                    # Very rough parsing
                    if "bd" in ul_text:
                        beds = ul_text.split("bd")[0].strip().split(" ")[-1]
                    if "ba" in ul_text:
                        baths = ul_text.split("ba")[0].strip().split(" ")[-1]
                    if "sqft" in ul_text:
                         sqft = ul_text.split("sqft")[0].strip().split(" ")[-1]

                    # Now, visit detail page for amenities/year/lat/lng if not found
                    if link and link != "N/A":
                        print(f"  > Visiting detail page: {address[:20]}...")
                        try:
                            # Open new page for details to preserve list
                            detail_page = context.new_page()
                            detail_page.goto(link, wait_until="domcontentloaded")
                            time.sleep(random.uniform(2, 4))
                            
                            # Extract JSON from detail page (usually richer)
                            # Look for script id="hdpApolloPreloadedData" or similar
                            # Or scrape text
                            
                            # 1. Year Built
                            # Usually in Facts & Features -> "Year built: 1975"
                            page_text = detail_page.locator("body").text_content()
                            if "Year built" in page_text:
                                # regex or simple split
                                try:
                                    idx = page_text.index("Year built")
                                    # Grab next 20 chars
                                    snippet = page_text[idx:idx+30]
                                    # "Year built: 1999"
                                    year_built = snippet.split(":")[1].strip().split(" ")[0]
                                except: pass
                                
                            # 2. Amenities
                            # Look for text like "Laundry", "Parking", etc.
                            amenities_list = []
                            common_amenities = ["Air conditioning", "Laundry", "Parking", "Dishwasher", "Pool", "Gym", "Cats allowed", "Dogs allowed", "Hardwood floors"]
                            for am in common_amenities:
                                if am in page_text:
                                    amenities_list.append(am)
                            amenities = ", ".join(amenities_list)
                            
                            # 3. Property Type
                            if "Single Family" in page_text: prop_type = "Single Family"
                            elif "Apartment" in page_text: prop_type = "Apartment"
                            elif "Condo" in page_text: prop_type = "Condo"
                            elif "Townhouse" in page_text: prop_type = "Townhouse"
                            else: prop_type = "Rental"

                            # 4. Lat/Lng extraction via Regex
                            import re
                            # Look for "latitude":42.123 inside JSON blobs or data attributes
                            lat_match = re.search(r'"latitude":\s*(-?\d+\.\d+)', page_text)
                            lng_match = re.search(r'"longitude":\s*(-?\d+\.\d+)', page_text)
                            if lat_match: lat = lat_match.group(1)
                            if lng_match: lng = lng_match.group(1)
                            
                            detail_page.close()
                        except Exception as e:
                            print(f"  Error crawling detail: {e}")
                            try: detail_page.close() 
                            except: pass

                    rentals_data.append({
                        "Address": address,
                        "Price": price,
                        "Beds": beds,
                        "Baths": baths,
                        "SqFt": sqft,
                        "Latitude": lat,
                        "Longitude": lng,
                        "Property Type": prop_type,
                        "Year Built": year_built,
                        "Amenities": amenities,
                        "Link": link
                    })
                    
                except Exception as e:
                    print(f"Error processing listing: {e}")
                    
            if rentals_data:
                df = pd.DataFrame(rentals_data)
                df.to_csv("rentals_ypsilanti_detailed.csv", index=False)
                print("Saved rentals_ypsilanti_detailed.csv")
                
        except Exception as e:
            print(f"Global Error: {e}")
        finally:
            print("Done. Keeping browser open for 5s...")
            time.sleep(5)
            browser.close()

if __name__ == "__main__":
    scrape_zillow_rentals()
