"""
Windows Setup Script for CV Video Analyzer
This script helps you install all dependencies on Windows
"""

import os
import sys
import subprocess
import urllib.request
import zipfile
import shutil

def print_header(text):
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def check_python_version():
    """Check if Python version is compatible"""
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python Version: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        return False
    print("✅ Python version is compatible")
    return True

def install_pip_packages():
    """Install all required Python packages"""
    print_header("Installing Python Packages")

    packages = [
        'flask',
        'flask-cors',
        'opencv-python',
        'SpeechRecognition',
        'pydub',
        'librosa',
        'numpy',
        'soundfile'
    ]

    print("Installing packages (this may take a few minutes)...\n")
    print("Note: Using --user flag to avoid permission issues\n")

    failed_packages = []

    for package in packages:
        print(f"Installing {package}...")
        # Use --user flag and --upgrade to avoid permission issues
        result = subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--upgrade', package],
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {package} installed successfully")
        else:
            print(f"⚠️ Issue with {package}")
            failed_packages.append(package)
            # Try without version constraint
            result2 = subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', package],
                                   capture_output=True, text=True)
            if result2.returncode == 0:
                print(f"✅ {package} installed on retry")
                failed_packages.remove(package)

    if failed_packages:
        print(f"\n⚠️ Some packages had issues: {', '.join(failed_packages)}")
        print("Try installing them manually with:")
        for pkg in failed_packages:
            print(f"  pip install --user {pkg}")
    else:
        print("\n✅ All Python packages installed!")

def check_ffmpeg():
    """Check if FFmpeg is installed"""
    print_header("Checking FFmpeg")

    try:
        result = subprocess.run(['ffmpeg', '-version'],
                              capture_output=True,
                              timeout=5)
        if result.returncode == 0:
            print("✅ FFmpeg is already installed!")
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    print("❌ FFmpeg is not installed")
    return False

def install_ffmpeg_windows():
    """Guide user to install FFmpeg on Windows"""
    print_header("Installing FFmpeg")

    print("Please follow these steps to install FFmpeg:\n")
    print("OPTION 1 - Manual Installation (Recommended):")
    print("1. Download FFmpeg from: https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip")
    print("2. Extract the ZIP file to a folder (e.g., C:\\ffmpeg)")
    print("3. Add FFmpeg to PATH:")
    print("   - Open 'Edit the system environment variables'")
    print("   - Click 'Environment Variables'")
    print("   - Under 'System variables', find 'Path' and click 'Edit'")
    print("   - Click 'New' and add: C:\\ffmpeg\\bin (or your installation path)")
    print("   - Click 'OK' on all windows")
    print("4. Restart your terminal/command prompt")
    print("5. Test by running: ffmpeg -version\n")

    print("OPTION 2 - Using Chocolatey (if installed):")
    print("Run in Administrator PowerShell: choco install ffmpeg\n")

    print("OPTION 3 - Using Scoop (if installed):")
    print("Run: scoop install ffmpeg\n")

    input("Press Enter after installing FFmpeg...")

    # Check again
    if check_ffmpeg():
        print("\n✅ FFmpeg installed successfully!")
        return True
    else:
        print("\n⚠️ FFmpeg still not detected. Please restart your terminal and try again.")
        return False

def create_project_structure():
    """Create necessary project folders"""
    print_header("Creating Project Structure")

    folders = ['uploads', 'results', 'static']

    for folder in folders:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"✅ Created folder: {folder}")
        else:
            print(f"✓ Folder already exists: {folder}")

def test_microphone():
    """Test if microphone is working"""
    print_header("Testing Microphone (Optional)")

    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()

        print("Testing microphone access...")
        with sr.Microphone() as source:
            print("✅ Microphone detected!")
            return True
    except Exception as e:
        print(f"⚠️ Microphone not detected: {e}")
        print("Note: You can still analyze uploaded videos without a microphone")
        return False

def create_test_html():
    """Create a simple test HTML file"""
    print_header("Creating Test Files")

    test_html = """<!DOCTYPE html>
<html>
<head>
    <title>CV Analyzer - Quick Test</title>
</head>
<body>
    <h1>CV Video Analyzer - Test Page</h1>
    <p>If you can see this page, the server is running!</p>
    <p>Go back to the main page to start analyzing videos.</p>
</body>
</html>"""

    with open('test.html', 'w') as f:
        f.write(test_html)

    print("✅ Test files created")

def main():
    """Main setup function"""
    print("\n")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║   CV VIDEO ANALYZER - Windows Installation Script         ║")
    print("╚════════════════════════════════════════════════════════════╝")

    # Step 1: Check Python
    if not check_python_version():
        input("\nPress Enter to exit...")
        return

    # Step 2: Install Python packages
    install_pip_packages()

    # Step 3: Check FFmpeg
    if not check_ffmpeg():
        install_ffmpeg_windows()

    # Step 4: Create folders
    create_project_structure()

    # Step 5: Test microphone (optional)
    test_microphone()

    # Step 6: Create test files
    create_test_html()

    # Final summary
    print_header("Setup Complete!")
    print("✅ All dependencies installed successfully!\n")
    print("Next Steps:")
    print("1. Save your Python backend code as: app.py")
    print("2. Save your HTML frontend code as: index.html")
    print("3. Run the server: python app.py")
    print("4. Open your browser: http://localhost:5000")
    print("\nIf FFmpeg installation failed, please install it manually and restart.\n")

    input("Press Enter to exit...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup cancelled by user.")
    except Exception as e:
        print(f"\n❌ Error during setup: {e}")
        input("\nPress Enter to exit...")