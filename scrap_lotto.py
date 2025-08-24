# scrape_powerball.py
import requests
import pandas as pd
import json
from datetime import datetime
from bs4 import BeautifulSoup
import re
from requests_html import HTMLSession

POWERBALL_URL = "https://www.powerball.com/previous-results"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/115.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def parse_powerball_html(html):
    """Extract Powerball results from HTML page."""
    results = []
    soup = BeautifulSoup(html, 'html.parser')
    
    # Look for draw results - this may need adjustment based on actual HTML structure
    draw_containers = soup.find_all(['div', 'article', 'section'], class_=re.compile(r'draw|result|number', re.I))
    
    for container in draw_containers:
        text = container.get_text().strip()
        
        # Try to extract date and numbers using regex patterns
        date_pattern = r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}|(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
        date_match = re.search(date_pattern, text)
        
        # Look for number patterns like "01 02 03 04 05 PB: 06"
        number_pattern = r'(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2}).*?(?:PB|Powerball).*?(\d{1,2})'
        numbers_match = re.search(number_pattern, text)
        
        if date_match and numbers_match:
            date_str = date_match.group(0)
            numbers = [int(numbers_match.group(i)) for i in range(1, 6)]
            powerball = int(numbers_match.group(6))
            
            # Look for PowerPlay multiplier
            powerplay_pattern = r'(?:PowerPlay|PP|x).*?(\d+)x?'
            powerplay_match = re.search(powerplay_pattern, text, re.I)
            powerplay = powerplay_match.group(1) + 'x' if powerplay_match else ''
            
            results.append([date_str] + numbers + [powerball, powerplay])
    
    return results


def scrape_powerball_data():
    """Fetch Powerball data using requests-html for JavaScript rendering."""
    try:
        print("Fetching Powerball data with JavaScript rendering...")
        session = HTMLSession()
        resp = session.get(POWERBALL_URL, headers=HEADERS, timeout=30)
        
        if resp.status_code == 200:
            print("Page fetched, rendering JavaScript...")
            resp.html.render(timeout=20, sleep=3)
            
            html_content = resp.html.html
            print(f"Rendered page length: {len(html_content)}")
            
            results = parse_powerball_html(html_content)
            
            if not results:
                print("No results found, inspecting rendered content...")
                soup = BeautifulSoup(html_content, 'html.parser')
                
                # Look for lottery result containers
                result_containers = soup.find_all(['div', 'table', 'tr'], attrs={
                    'class': re.compile(r'result|draw|number|winner', re.I)
                })
                
                if result_containers:
                    print(f"Found {len(result_containers)} result containers")
                    for i, container in enumerate(result_containers[:3]):
                        print(f"  Container {i+1}: {container.get_text()[:150]}")
                else:
                    # Look for any number sequences
                    number_sequences = re.findall(r'\b\d{1,2}\s+\d{1,2}\s+\d{1,2}\s+\d{1,2}\s+\d{1,2}\b', html_content)
                    if number_sequences:
                        print(f"Found {len(number_sequences)} number sequences:")
                        for seq in number_sequences[:5]:
                            print(f"  {seq}")
                    else:
                        print("Page content sample:")
                        print(html_content[:1000])
            
            return results
        else:
            print(f"Failed to fetch page: {resp.status_code}")
            return []
            
    except Exception as e:
        print(f"Error during scraping: {e}")
        return []


if __name__ == "__main__":
    rows = scrape_powerball_data()
    if not rows:
        print("No data scraped.")
    else:
        df = pd.DataFrame(rows, columns=["Date", "Num1", "Num2", "Num3", "Num4", "Num5", "Powerball", "PowerPlay"])
        df.to_csv("powerball_results.csv", index=False)
        print("Saved to powerball_results.csv")
        print(f"Successfully scraped {len(rows)} Powerball draws:")
        print(df.head())

