import os
from dotenv import load_dotenv
import requests
import pandas as pd

load_dotenv('.env.local')

def fetch_rentcast_listings():
    api_key = os.getenv('RENTCAST_API_KEY')
    if not api_key:
        raise ValueError("RENTCAST_API_KEY environment variable not set")
    url = "https://api.rentcast.io/v1/listings/rental/long-term"
    
    params = {
        "city": "Ypsilanti",
        "state": "MI",
        "status": "Active",
        "limit": 500
    }
    
    headers = {
        "accept": "application/json",
        "X-Api-Key": api_key
    }
    
    print(f"Fetching listings from RentCast (limit={params['limit']})...")
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        
        data = response.json()
        listings = data if isinstance(data, list) else data.get("listings", []) # API usually returns list or dict with key
        # Checked docs validation: endpoint returns an array of listing objects? Or wrapper?
        # Usually it returns an array directly or inside a key. We'll handle both basic cases safely.
        # Actually docs say it returns [] of listings.
        
        if not listings:
            print("No listings found.")
            return

        print(f"Found {len(listings)} listings. Processing...")
        
        processed_data = []
        
        for item in listings:
            # key fields
            address = item.get("addressLine1", "N/A")
            price = item.get("price", "N/A")
            beds = item.get("bedrooms", "N/A")
            baths = item.get("bathrooms", "N/A")
            sqft = item.get("squareFootage", "N/A")
            lat = item.get("latitude", "N/A")
            lng = item.get("longitude", "N/A")
            prop_type = item.get("propertyType", "N/A")
            year_built = item.get("yearBuilt", "N/A")
            
            # features is often a list
            features_list = item.get("features", [])
            amenities = ", ".join(features_list) if features_list else "N/A"
            
            # Construct link (RentCast doesn't give a public link always, but might give an id or source)
            # We can construct a link if 'id' exists, but it's internal. 
            # Often 'formattedAddress' is available.
            
            processed_data.append({
                "Address": address,
                "Price": price,
                "Beds": beds,
                "Baths": baths,
                "SqFt": sqft,
                "Latitude": lat,
                "Longitude": lng,
                "Property Type": prop_type,
                "Year Built": year_built,
                "Amenities": amenities
            })
            
        # Save to CSV
        df = pd.DataFrame(processed_data)
        df.to_csv("rentals_rentcast.csv", index=False)
        print(f"Successfully saved {len(df)} listings to rentals_rentcast.csv")
        
    except Exception as e:
        print(f"Error fetching data: {e}")
        if 'response' in locals():
            print(f"Response: {response.text}")

if __name__ == "__main__":
    fetch_rentcast_listings()
