import subprocess
import sys

def run_module(module_name: str):
    full_module_path = f"ingestion.{module_name}"
    
    print(f"\n{'='*50}")
    print(f"🚀 RUNNING: {full_module_path}")
    print(f"{'='*50}\n")
    
    # We use sys.executable to ensure it uses your active venv's python
    result = subprocess.run([sys.executable, "-m", full_module_path])
    
    if result.returncode != 0:
        print(f"\n❌ ERROR: {full_module_path} failed!")
        print("Halting the pipeline to prevent corrupted data.")
        sys.exit(1)
        
    print(f"\n✅ {full_module_path} completed successfully.")

def run_all():
    print("\n🌟 STARTING FULL KNOWLEDGE BASE INGESTION PIPELINE 🌟\n")
    
    # The exact sequence of your pipeline modules
    pipeline = [
        "loader_run",       # 1. Parse local files (PDF, DOCX, etc.)
        "web_loader",       # 2. Scrape website data
        "chunk_run",        # 3. Split everything into sentences/nodes
        "embed_and_store"   # 4. Embed via HF and push to EC2 Qdrant
    ]
    
    for module in pipeline:
        run_module(module)
        
    print(f"\n🎉 PIPELINE COMPLETE! Your Qdrant database is fully up to date.\n")

if __name__ == "__main__":
    run_all()