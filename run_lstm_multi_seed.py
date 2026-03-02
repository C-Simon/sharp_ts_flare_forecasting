#!/usr/bin/env python3
"""
LSTM Multi-Seed Baseline Runner
Runs LSTM baseline with 3 different seeds for fair comparison with Transformer ablation study.
"""

import os
import subprocess
import time
import sys
from pathlib import Path

def run_lstm_seed(seed, session_name):
    """Run LSTM baseline for a specific seed in a tmux session."""
    config_file = f"configs/base/config_m_22f_chrono_all_lstm_s{seed}.py"
    
    # Check if config file exists
    if not os.path.exists(config_file):
        print(f"❌ Config file not found: {config_file}")
        return None
    
    # Create tmux session
    session_cmd = f"tmux new-session -d -s {session_name}"
    subprocess.run(session_cmd, shell=True, check=True)
    
    base_dir = os.environ.get("SHARP_FLARE_BASE", os.path.dirname(os.path.abspath(__file__)))
    # Prepare the command to run in tmux
    cmd = f"""
    cd {base_dir}
    source venv/bin/activate
    export CUDA_VISIBLE_DEVICES=0
    python3 train.py --config {config_file}
    """
    
    # Send command to tmux session
    tmux_cmd = f'tmux send-keys -t {session_name} "{cmd}" Enter'
    subprocess.run(tmux_cmd, shell=True, check=True)
    
    print(f"✅ Started LSTM baseline seed {seed} in tmux session '{session_name}'")
    print(f"   📁 Results will be saved to: results/lstm_s{seed}/")
    return session_name

def check_session_status(session_name):
    """Check if a tmux session is still running."""
    try:
        result = subprocess.run(f"tmux list-sessions | grep {session_name}", 
                              shell=True, capture_output=True, text=True)
        return result.returncode == 0
    except:
        return False

def main():
    """Main function to run LSTM baseline with 3 seeds."""
    print("🚀 Starting LSTM Multi-Seed Baseline Study")
    print("=" * 50)
    
    # Configuration
    seeds = [0, 1, 2]
    base_session_name = "lstm_baseline"
    
    # Check if config files exist
    config_files = [f"configs/base/config_m_22f_chrono_all_lstm_s{seed}.py" for seed in seeds]
    missing_configs = [f for f in config_files if not os.path.exists(f)]
    
    if missing_configs:
        print(f"❌ Missing config files: {missing_configs}")
        sys.exit(1)
    
    print(f"📁 Using configs: {config_files}")
    print(f"🌱 Running seeds: {seeds}")
    print(f"📂 Results will be saved to: results/lstm_s0/, results/lstm_s1/, results/lstm_s2/")
    print()
    
    # Start all sessions
    sessions = []
    for seed in seeds:
        session_name = f"{base_session_name}_s{seed}"
        
        # Check if session already exists
        if check_session_status(session_name):
            print(f"⚠️  Session {session_name} already exists. Skipping...")
            continue
        
        try:
            session = run_lstm_seed(seed, session_name)
            sessions.append((session, seed))
            time.sleep(2)  # Small delay between starts
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to start session for seed {seed}: {e}")
            continue
    
    if not sessions:
        print("❌ No sessions started successfully")
        sys.exit(1)
    
    print(f"\n✅ Started {len(sessions)} LSTM baseline sessions")
    print("\n📊 Session Status:")
    print("-" * 30)
    
    # Monitor sessions
    running_sessions = sessions.copy()
    completed_sessions = []
    
    while running_sessions:
        print(f"\n⏰ Checking sessions... ({len(running_sessions)} running)")
        
        for session_name, seed in running_sessions.copy():
            if check_session_status(session_name):
                print(f"🔄 Seed {seed} ({session_name}): Running...")
            else:
                print(f"✅ Seed {seed} ({session_name}): Completed!")
                completed_sessions.append((session_name, seed))
                running_sessions.remove((session_name, seed))
        
        if running_sessions:
            print("⏳ Waiting 30 seconds before next check...")
            time.sleep(30)
    
    print(f"\n🎉 All LSTM baseline runs completed!")
    print(f"📁 Results will be in: results/lstm/")
    print(f"🔍 Check individual session logs with: tmux attach -t <session_name>")
    
    # Show results directory structure
    results_dir = Path("results/lstm")
    if results_dir.exists():
        print(f"\n📂 Results directory contents:")
        for item in sorted(results_dir.iterdir()):
            if item.is_dir():
                print(f"   📁 {item.name}")
    
    print(f"\n💡 To analyze results, run:")
    print(f"   python3 ablation/analyze_baseline_results.py")

if __name__ == "__main__":
    main()
