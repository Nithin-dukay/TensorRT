#!/usr/bin/env python3
"""
Load Testing Script for TensorRT-LLM on Triton Server
Fixes GitHub Issue #4589: Low RPS (<1.0) performance

This script performs comprehensive load testing to verify performance improvements
after applying the optimized configuration.

Usage:
    python load_test.py --url http://localhost:8080 --requests 100 --concurrency 32
"""

import asyncio
import aiohttp
import time
import argparse
import json
import statistics
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import sys


@dataclass
class RequestResult:
    """Result of a single request"""
    request_id: int
    success: bool
    latency: float
    tokens_generated: int = 0
    error: str = ""
    timestamp: float = 0.0


@dataclass
class BenchmarkResults:
    """Aggregated benchmark results"""
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_duration: float
    throughput_rps: float
    avg_latency: float
    median_latency: float
    p95_latency: float
    p99_latency: float
    min_latency: float
    max_latency: float
    total_tokens: int
    tokens_per_second: float


class LoadTester:
    """Load testing client for TensorRT-LLM"""
    
    def __init__(self, base_url: str, timeout: int = 120):
        self.base_url = base_url.rstrip('/')
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        
        # Test prompts of varying lengths
        self.prompts = [
            "Explain quantum computing in simple terms.",
            "What are the benefits of renewable energy sources compared to fossil fuels?",
            "Describe the process of photosynthesis in plants and its importance to life on Earth.",
            "How does machine learning work? Explain the basic concepts of training and inference.",
            "What is the theory of relativity? Explain both special and general relativity.",
            "Discuss the impact of artificial intelligence on modern society and future implications.",
            "Explain the water cycle and its role in Earth's climate system.",
            "What are the main differences between prokaryotic and eukaryotic cells?",
            "Describe the structure and function of DNA in living organisms.",
            "How do neural networks learn from data? Explain backpropagation and gradient descent.",
        ]
    
    async def send_request(
        self, 
        session: aiohttp.ClientSession, 
        prompt: str, 
        request_id: int,
        max_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> RequestResult:
        """Send a single inference request"""
        
        # Construct payload for Triton's generate endpoint
        payload = {
            "text_input": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False
        }
        
        url = f"{self.base_url}/v2/models/ensemble/generate"
        start_time = time.time()
        
        try:
            async with session.post(url, json=payload) as response:
                if response.status == 200:
                    result = await response.json()
                    latency = time.time() - start_time
                    
                    # Extract token count if available
                    tokens = 0
                    if isinstance(result, dict):
                        if "text_output" in result:
                            tokens = len(result["text_output"].split())
                        elif "outputs" in result:
                            tokens = len(str(result["outputs"]).split())
                    
                    return RequestResult(
                        request_id=request_id,
                        success=True,
                        latency=latency,
                        tokens_generated=tokens,
                        timestamp=start_time
                    )
                else:
                    error_text = await response.text()
                    return RequestResult(
                        request_id=request_id,
                        success=False,
                        latency=time.time() - start_time,
                        error=f"HTTP {response.status}: {error_text}",
                        timestamp=start_time
                    )
        except asyncio.TimeoutError:
            return RequestResult(
                request_id=request_id,
                success=False,
                latency=time.time() - start_time,
                error="Request timeout",
                timestamp=start_time
            )
        except Exception as e:
            return RequestResult(
                request_id=request_id,
                success=False,
                latency=time.time() - start_time,
                error=str(e),
                timestamp=start_time
            )
    
    async def run_benchmark(
        self,
        num_requests: int,
        concurrency: int,
        max_tokens: int = 100
    ) -> BenchmarkResults:
        """Run load test with specified parameters"""
        
        print(f"\n{'='*60}")
        print(f"Starting Load Test")
        print(f"{'='*60}")
        print(f"Target URL: {self.base_url}")
        print(f"Total Requests: {num_requests}")
        print(f"Concurrency: {concurrency}")
        print(f"Max Tokens: {max_tokens}")
        print(f"{'='*60}\n")
        
        results: List[RequestResult] = []
        start_time = time.time()
        
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            # Create all tasks
            tasks = []
            for i in range(num_requests):
                prompt = self.prompts[i % len(self.prompts)]
                task = self.send_request(
                    session, 
                    prompt, 
                    i, 
                    max_tokens=max_tokens
                )
                tasks.append(task)
            
            # Execute with concurrency limit
            semaphore = asyncio.Semaphore(concurrency)
            
            async def bounded_request(task):
                async with semaphore:
                    return await task
            
            # Progress tracking
            completed = 0
            for coro in asyncio.as_completed([bounded_request(t) for t in tasks]):
                result = await coro
                results.append(result)
                completed += 1
                
                if completed % 10 == 0 or completed == num_requests:
                    elapsed = time.time() - start_time
                    current_rps = completed / elapsed if elapsed > 0 else 0
                    print(f"Progress: {completed}/{num_requests} "
                          f"({completed*100//num_requests}%) - "
                          f"Current RPS: {current_rps:.2f}")
        
        total_duration = time.time() - start_time
        
        # Calculate statistics
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]
        
        if not successful:
            print("\nERROR: All requests failed!")
            for r in failed[:5]:  # Show first 5 errors
                print(f"  Request {r.request_id}: {r.error}")
            sys.exit(1)
        
        latencies = [r.latency for r in successful]
        total_tokens = sum(r.tokens_generated for r in successful)
        
        return BenchmarkResults(
            total_requests=num_requests,
            successful_requests=len(successful),
            failed_requests=len(failed),
            total_duration=total_duration,
            throughput_rps=len(successful) / total_duration,
            avg_latency=statistics.mean(latencies),
            median_latency=statistics.median(latencies),
            p95_latency=statistics.quantiles(latencies, n=20)[18] if len(latencies) > 1 else latencies[0],
            p99_latency=statistics.quantiles(latencies, n=100)[98] if len(latencies) > 1 else latencies[0],
            min_latency=min(latencies),
            max_latency=max(latencies),
            total_tokens=total_tokens,
            tokens_per_second=total_tokens / total_duration
        )
    
    def print_results(self, results: BenchmarkResults):
        """Print formatted benchmark results"""
        
        print(f"\n{'='*60}")
        print(f"Benchmark Results")
        print(f"{'='*60}")
        print(f"\nRequest Statistics:")
        print(f"  Total Requests:      {results.total_requests}")
        print(f"  Successful:          {results.successful_requests} "
              f"({results.successful_requests*100//results.total_requests}%)")
        print(f"  Failed:              {results.failed_requests} "
              f"({results.failed_requests*100//results.total_requests}%)")
        
        print(f"\nThroughput:")
        print(f"  Duration:            {results.total_duration:.2f}s")
        print(f"  Requests/sec:        {results.throughput_rps:.2f} RPS")
        print(f"  Tokens/sec:          {results.tokens_per_second:.2f}")
        
        print(f"\nLatency Statistics:")
        print(f"  Average:             {results.avg_latency:.3f}s")
        print(f"  Median:              {results.median_latency:.3f}s")
        print(f"  P95:                 {results.p95_latency:.3f}s")
        print(f"  P99:                 {results.p99_latency:.3f}s")
        print(f"  Min:                 {results.min_latency:.3f}s")
        print(f"  Max:                 {results.max_latency:.3f}s")
        
        print(f"\n{'='*60}")
        
        # Performance assessment
        if results.throughput_rps < 1.0:
            print("⚠️  WARNING: Throughput is very low (<1 RPS)")
            print("   Consider applying the optimized configuration from Issue #4589")
        elif results.throughput_rps < 10.0:
            print("⚠️  Performance is below optimal")
            print("   Review configuration and consider increasing batch size")
        elif results.throughput_rps < 30.0:
            print("✓  Good performance")
        else:
            print("✓  Excellent performance!")
        
        print(f"{'='*60}\n")
    
    def save_results(self, results: BenchmarkResults, filename: str = "benchmark_results.json"):
        """Save results to JSON file"""
        with open(filename, 'w') as f:
            json.dump(asdict(results), f, indent=2)
        print(f"Results saved to {filename}")


async def main():
    parser = argparse.ArgumentParser(
        description="Load testing tool for TensorRT-LLM on Triton Server"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8080",
        help="Base URL of Triton server (default: http://localhost:8080)"
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=100,
        help="Total number of requests to send (default: 100)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=32,
        help="Number of concurrent requests (default: 32)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum tokens to generate per request (default: 100)"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Request timeout in seconds (default: 120)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_results.json",
        help="Output file for results (default: benchmark_results.json)"
    )
    
    args = parser.parse_args()
    
    # Create tester and run benchmark
    tester = LoadTester(args.url, timeout=args.timeout)
    
    try:
        results = await tester.run_benchmark(
            num_requests=args.requests,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens
        )
        
        tester.print_results(results)
        tester.save_results(results, args.output)
        
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
