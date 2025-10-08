#!/usr/bin/env python3
"""
Test LM Studio Connection
Path: test_lm_studio.py
"""

import requests
import json
import asyncio
import aiohttp


def test_lm_studio_sync():
    """Test LM Studio connection synchronously"""
    print("Testing LM Studio Connection (Sync)")
    print("=" * 40)

    # Test models endpoint
    try:
        response = requests.get("http://localhost:1234/v1/models", timeout=5)
        if response.status_code == 200:
            models = response.json()
            print("✓ LM Studio is running")
            print(f"✓ Available models: {len(models.get('data', []))}")
            for model in models.get('data', []):
                print(f"  - {model.get('id', 'unknown')}")
        else:
            print(f"✗ LM Studio responded with status {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Cannot connect to LM Studio: {e}")
        print("Make sure LM Studio is running on localhost:1234")
        return False

    # Test completion endpoint
    try:
        print("\nTesting completion...")
        payload = {
            "model": "local-model",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say hello briefly."}
            ],
            "max_tokens": 50,
            "temperature": 0.3
        }

        response = requests.post(
            "http://localhost:1234/v1/chat/completions",
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            data = response.json()
            message = data['choices'][0]['message']['content']
            print(f"✓ Completion successful: {message[:50]}...")
            return True
        else:
            print(f"✗ Completion failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False

    except Exception as e:
        print(f"✗ Completion test failed: {e}")
        return False


async def test_lm_studio_async():
    """Test LM Studio connection asynchronously"""
    print("\nTesting LM Studio Connection (Async)")
    print("=" * 40)

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            # Test models endpoint
            async with session.get("http://localhost:1234/v1/models") as response:
                if response.status == 200:
                    models = await response.json()
                    print("✓ Async connection successful")
                else:
                    print(f"✗ Async connection failed: {response.status}")
                    return False

            # Test completion
            payload = {
                "model": "local-model",
                "messages": [
                    {"role": "system", "content": "You are an HR analyst."},
                    {"role": "user",
                     "content": "Analyze this candidate briefly: Python developer with 3 years experience."}
                ],
                "max_tokens": 100,
                "temperature": 0.3
            }

            async with session.post(
                    "http://localhost:1234/v1/chat/completions",
                    json=payload
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    message = data['choices'][0]['message']['content']
                    print(f"✓ Async completion successful: {message[:50]}...")
                    return True
                else:
                    print(f"✗ Async completion failed: {response.status}")
                    return False

    except Exception as e:
        print(f"✗ Async test failed: {e}")
        return False


def test_cv_matcher_llm():
    """Test the CV matcher LLM client specifically"""
    print("\nTesting CV Matcher LLM Integration")
    print("=" * 40)

    try:
        # Import the fixed LLM client
        import sys
        sys.path.append('.')

        # Try to import from ultimate_cv_matcher
        try:
            from ultimate_cv_matcher import LLMClient
            print("✓ Imported LLMClient from ultimate_cv_matcher")
        except ImportError:
            print("✗ Could not import LLMClient")
            return False

        # Test the client
        client = LLMClient()

        if client.current_provider:
            print(f"✓ LLM client initialized with provider: {client.current_provider}")
            print(f"✓ Available providers: {len(client.available_providers)}")
        else:
            print("✗ No LLM providers available")
            return False

        # Test analysis
        candidate_data = {
            "name": "Test Candidate",
            "experience_years": 3,
            "skills": ["python", "machine learning"],
            "urls": []
        }

        job_description = "Looking for Python developer with ML experience"

        # Run async analysis
        async def test_analysis():
            result = await client.analyze_candidate(candidate_data, job_description)
            return result

        result = asyncio.run(test_analysis())

        if result and len(result) > 10:
            print(f"✓ Analysis successful: {result[:100]}...")
            return True
        else:
            print(f"✗ Analysis failed or empty result")
            return False

    except Exception as e:
        print(f"✗ CV Matcher LLM test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("LM Studio Integration Test")
    print("=" * 50)

    # Run sync test
    sync_success = test_lm_studio_sync()

    # Run async test
    async_success = asyncio.run(test_lm_studio_async())

    # Run CV matcher specific test
    cv_success = test_cv_matcher_llm()

    print("\n" + "=" * 50)
    print("TEST RESULTS:")
    print(f"Sync Connection: {'✓ PASS' if sync_success else '✗ FAIL'}")
    print(f"Async Connection: {'✓ PASS' if async_success else '✗ FAIL'}")
    print(f"CV Matcher Integration: {'✓ PASS' if cv_success else '✗ FAIL'}")

    if all([sync_success, async_success, cv_success]):
        print("\n🎉 All tests passed! LM Studio integration is working.")
    else:
        print("\n❌ Some tests failed. Check LM Studio setup:")
        print("1. Make sure LM Studio is running")
        print("2. Load a model in LM Studio")
        print("3. Check that the server is on localhost:1234")
        print("4. Verify the model is working in LM Studio's chat interface")


if __name__ == "__main__":
    main()