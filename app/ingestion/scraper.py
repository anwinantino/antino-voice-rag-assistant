import requests
from bs4 import BeautifulSoup

class WebScraper:
    def scrape(self, url: str) -> dict:
        """
        Scrapes a URL and extracts text, image URLs, and tables.
        """
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Extract Text
        paragraphs = soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'li'])
        text_content = "\n".join([p.get_text() for p in paragraphs])
        
        # Extract Image URLs
        images = soup.find_all('img')
        image_urls = []
        for img in images:
            src = img.get('src')
            if src:
                # Resolve relative URLs if needed, assuming absolute for simplicity
                if src.startswith('/'):
                    from urllib.parse import urljoin
                    src = urljoin(url, src)
                image_urls.append(src)
        
        # Extract Tables
        tables = soup.find_all('table')
        table_htmls = [str(table) for table in tables]
        
        return {
            "url": url,
            "text": text_content,
            "images": image_urls,
            "tables": table_htmls
        }
