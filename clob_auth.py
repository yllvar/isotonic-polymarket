import os
from py_clob_client.client import ClobClient
from dotenv import load_dotenv

load_dotenv()

def generate_creds():
    host = "https://clob.polymarket.com"
    chain_id = 137 # Polygon Mainnet
    private_key = os.getenv("PRIVATE_KEY")
    
    if not private_key:
        print("Error: PRIVATE_KEY not found in .env. Please add it first.")
        return

    print(f"Authenticating for Wallet with Chain ID {chain_id}...")
    
    try:
        client = ClobClient(host, key=private_key, chain_id=chain_id)
        creds = client.create_or_derive_api_creds()
        
        print("\n--- NEW POLYMARKET API CREDENTIALS ---")
        print(f"POLY_API_KEY={creds.api_key}")
        print(f"POLY_API_SECRET={creds.api_secret}")
        print(f"POLY_API_PASSPHRASE={creds.api_passphrase}")
        print("--------------------------------------")
        print("ACTION: Copy/Paste these into your .env file to enable live execution.")
    except Exception as e:
        print(f"Failed to derive credentials: {e}")

if __name__ == "__main__":
    generate_creds()
