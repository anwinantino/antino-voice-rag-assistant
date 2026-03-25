import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time

def crawl_site(start_url, max_pages=30):
    visited = set()
    to_visit = [start_url]
    base_domain = urlparse(start_url).netloc
    count = 0

    while to_visit and count < max_pages:
        current = to_visit.pop(0)
        if current in visited:
            continue
            
        visited.add(current)
        print(f"Crawling {count}/{max_pages}: {current}")
        
        try:
            # Tell backend to ingest this
            res = requests.post("http://localhost:8005/api/upload", json={"url": current})
            if res.status_code == 200:
                count += 1
            
            # Fetch links from the page
            page = requests.get(current)
            soup = BeautifulSoup(page.text, 'html.parser')
            
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                full_url = urljoin(current, href)
                parsed_url = urlparse(full_url)
                
                # Only follow internal links
                if parsed_url.netloc == base_domain:
                    # Strip fragments
                    clean_url = parsed_url.scheme + "://" + parsed_url.netloc + parsed_url.path
                    if clean_url not in visited and clean_url not in to_visit:
                        to_visit.append(clean_url)
                        
            # Polite delay to not overwhelm the ingestion threads immediately
            time.sleep(1)
            
        except Exception as e:
            print(f"Failed to process {current}: {e}")

if __name__ == "__main__":
    print("Starting recursive deep crawl of antino.com...")
    crawl_site("https://www.antino.com/")
    print("Crawl complete!")
