import os
import json

import argparse

from flask import Flask, make_response, redirect, url_for
from flask import request, jsonify, render_template

from evidence_retrieval import EvidenceRetrieval

from pprint import pprint

from threading import Semaphore

# def run_api_server(
#     test_dataset_type = "",
#     enable_entailment_check = False,
#     max_concurrency = 4,
# ):
  
def run_api_server():
    
    test_dataset_type = os.getenv("TEST_DATASET_TYPE")
    enable_entailment_check = os.getenv("ENABLE_ENTAILMENT_CHECK", "true")
    max_concurrency = 4
    
    print("Starting Evidence API Server...")
    print(f"Enable Entailment Check: {enable_entailment_check}")
    
    # gate = Semaphore(max_concurrency)
    evid_retrieval = EvidenceRetrieval(test_dataset_type = test_dataset_type, consider_entailment = enable_entailment_check)
    
    app = Flask(__name__)

    # os.environ["FLASK_RUN_HOST"] = "0.0.0.0"

    @app.route('/search', methods = ["GET"])
    def search():
        query = request.args.get('query')
        evidences = evid_retrieval.search_evidence(query = query)
        return {
            "query": query,
            "evidences": evidences
        }


    @app.route('/search_with_claim', methods = ["GET"])
    def search_with_claim():
        query = request.args.get('query')
        claim = request.args.get("claim")
        context = ""
        
        if request.args.get("context") is not None:
            context = request.args.get("context")
        
        # with gate:
        #     evidences = evid_retrieval.search_evidence(
        #         query = query,
        #         claim = claim,
        #         context = context
        #     )
        
        evidences = evid_retrieval.search_evidence(
            query = query,
            claim = claim,
            context = context
        )
        
        return {
            "query": query,
            "claim": claim,
            "context": context,
            "evidences": evidences
        }

    @app.route('/search_by_source', methods = ["GET"])
    def search_by_source():
        query = request.args.get('query')
        sources = json.loads(request.args.get('sources'))
        
        evidences = evid_retrieval.search_evidence_by_sources(query = query, sources = sources)
        return {
            "query": query,
            "sources": sources,
            "evidences": evidences
        }


    @app.route('/search_by_source_with_claim', methods = ["GET"])
    def search_by_source_with_claim():
        query = request.args.get('query')
        sources = json.loads(request.args.get('sources'))
        
        claim = request.args.get("claim")
        context = ""
        
        if request.args.get("context") is not None:
            context = request.args.get("context")
        
        evidences = evid_retrieval.search_evidence_by_sources(
            query = query,
            sources = sources,
            claim = claim,
            context = context
        )
        return {
            "query": query,
            "sources": sources,
            "claim": claim,
            "context": context,
            "evidences": evidences
        }

    
    return app
    # app.run(host = host, port = port)
    # app.run(host = os.environ["FLASK_RUN_HOST"], port = os.environ["FLASK_RUN_PORT"])
    
def input_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dataset_type", type = str, default = "")
    parser.add_argument("--enable_entailment_check", type = str, default = "false", choices = ["true", "false"])
    parser.add_argument("--host", type = str, default = "0.0.0.0")
    parser.add_argument("--port", type = str, default = "3000")
    parser.add_argument("--max_concurrency", type = int, default = 4)
    args = parser.parse_args()
    argparse_dict = vars(args)
    
    return argparse_dict


if __name__ == "__main__":
    
    # argparse_dict = input_parser()
    
    # os.environ["FLASK_RUN_HOST"] = argparse_dict["host"]
    # os.environ["FLASK_RUN_PORT"] = argparse_dict["port"]
    # os.environ["EVIDENCE_DB_TEST_DATASET"] = argparse_dict["test_dataset_type"]
    # os.environ["ENABLE_ENTAILMENT_CHECK"] = argparse_dict["enable_entailment_check"]
    
    # os.environ["FLASK_RUN_HOST"] = os.getenv["host"]
    # os.environ["FLASK_RUN_PORT"] = int(os.getenv["port"])
    
    
    host = os.getenv("FLASK_RUN_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_RUN_PORT", 3000))
    
    # app = run_api_server(
    #     test_dataset_type = argparse_dict["test_dataset_type"],
    #     enable_entailment_check = True if argparse_dict["enable_entailment_check"].lower() == "true" else False,
    #     max_concurrency = argparse_dict["max_concurrency"]
    #     host = host,
    #     port =
    # )
    
    app = run_api_server()
    
    
    