import os
import json
import re
import sys

import torch

import pandas as pd

from pprint import pprint

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import JSONLoader
from langchain_community.document_loaders.csv_loader import CSVLoader

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma
from langchain_community.vectorstores import utils as chromautils

from sentence_transformers import util as stc_util
from sentence_transformers import SentenceTransformer

from FlagEmbedding import FlagModel

from datasets import load_dataset, Dataset

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from tqdm import tqdm

class EvidenceRetrieval():
    def __init__(self, 
                 test_dataset_type,
                 mode = "search", 
                 db_type = "faiss",
                 consider_entailment = True):
        
        self.db_type = db_type
        
        self.consider_entailment = consider_entailment
        
        test_dataset_type = test_dataset_type.split(",")
        test_dataset_type = [tdt.strip().lower() for tdt in test_dataset_type]
        
        td_type = []
        for tdt in test_dataset_type:
            if tdt in "mm_covid19":
                td_type.append("mm-covid19_news")
            else:
                 td_type.append(tdt)
            
        self.test_dataset_type = td_type

        print(self.test_dataset_type)
        
        self.evidence_database_providers = ["nih", "cdc", "litcovid", "politifact", "mmcovar", "recovery", "mm-covid19_news", "cord_19"]
        self.search_evidence_database_providers = ["nih", "cdc", "litcovid", "politifact", "mmcovar", "recovery", "mm-covid19_news", "cord_19"]
        
        for tdt in self.test_dataset_type:
            if tdt in self.evidence_database_providers:
                self.evidence_database_providers.remove(tdt)
        
        print(f"Evidence Database Providers: {self.evidence_database_providers}")
        
        # self.entailment_function = Entailment()
        self.embeddings = HuggingFaceEmbeddings(
            model_name = "sentence-transformers/multi-qa-mpnet-base-dot-v1",
            model_kwargs = {'device':'cuda'}, # Pass the model configuration options
            encode_kwargs = {'normalize_embeddings': False} # Pass the encoding options
        )
        self.local_search_embedder = SentenceTransformer(
            "sentence-transformers/multi-qa-mpnet-base-dot-v1",
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        # Check if Evidence DB exist, if not then build
        
        self.model = FlagModel('BAAI/bge-reranker-v2-gemma',
                                query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
                                use_fp16=True)
        
        
        self.faiss_evidence_dir = "database/{source}_index_langchain.faiss".strip()
        self.chroma_evidence_dir = "database/{source}_index_langchain.chroma".strip()    
        
        if self.db_type == "faiss":
            evidence_db_dir = self.faiss_evidence_dir.format(source = self.evidence_database_providers[0])
        elif self.db_type == "chroma":
            evidence_db_dir = self.chroma_evidence_dir.format(source = self.evidence_database_providers[0])
            
        if not os.path.exists(evidence_db_dir):
            print(f"Datbase is not exist, Building the Evidence Database with {self.db_type}")
            self.build_evidence_database(db_type = self.db_type)
        
        self.evidence_db = {}
        
        self.max_search_threshold = 3
        
        self.entailment_model = AutoModelForSequenceClassification.from_pretrained("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
        self.entailment_tokenizer = AutoTokenizer.from_pretrained("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")

    @torch.inference_mode()
    def prepare_database_runtime(self):
        evidence_db = {}
        if self.db_type == "faiss":
            print("DATABASE PROVIDER:")
            print(self.evidence_database_providers)
            
            for db_provider in self.evidence_database_providers:
                print(f"initialize {db_provider} database")
                evidence_db[db_provider] = FAISS.load_local(self.faiss_evidence_dir.format(source = db_provider), self.embeddings, allow_dangerous_deserialization=True)
        elif self.db_type == "chroma":    
            for db_provider in self.evidence_database_providers:
                evidence_db[db_provider] = Chroma(persist_directory = self.chroma_evidence_dir.format(source = db_provider), embedding_function = self.embeddings)
        return evidence_db
    
    def entaiment_check(self, query, evidence):
        inputs = self.entailment_tokenizer(query, evidence, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            logits = self.entailment_model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1).squeeze().tolist()
        entailment_prob = probabilities[2]  # Probability of the "entailment" class
        contradiction_prob = probabilities[0]  # Probability of the "contradiction" class
        neutral_prob = probabilities[1]  # Probability of the "neutral" class
        
        # print(f"Entailment: {entailment_prob}, Contradiction: {contradiction_prob}, Neutral: {neutral_prob}")
        
        if entailment_prob > contradiction_prob and entailment_prob > neutral_prob:
            return {"status": "entailment", "prob": entailment_prob, "entailment_prob": entailment_prob, "contradiction_prob": contradiction_prob, "neutral_prob": neutral_prob}
        elif contradiction_prob > entailment_prob and contradiction_prob > neutral_prob:
            return {"status": "contradiction", "prob": contradiction_prob, "entailment_prob": entailment_prob, "contradiction_prob": contradiction_prob, "neutral_prob": neutral_prob}
        else:
            return {"status": "neutral", "prob": neutral_prob, "entailment_prob": entailment_prob, "contradiction_prob": contradiction_prob, "neutral_prob": neutral_prob}

    def metadata_func(self, record: dict, metadata: dict) -> dict:
        if record.get("url") is None or record.get("url") == "":
            metadata["url"] = record.get("title_url")
        elif record.get("url") is not None or record.get("url") != "":
            metadata["url"] = record.get("url")
        else:
            metadata["url"] = ""
            
        if record.get("url_source") is not None or record.get("url_source") != "":
            metadata["url"] = record.get("url_source")
            
        if record.get("title") is not None or record.get("title" != ""):
            metadata["title"] = record.get("title")
        else:
            metadata["title"] = ""
        
        if record.get("abstract") is not None or record.get("abstract" != ""):
            metadata["abstract"] = record.get("abstract")
        else:
            metadata["abstract"] = ""
        
        metadata["summary"] = record.get("summary")
        
        if "source" in metadata:
            source = metadata["source"].split("/")
            metadata["source"] = "/".join(source)

        return metadata

    def data_loader(self, source, content_key = "summary"):
        loader = JSONLoader(
            file_path = f"database/{source}_covid_evidence_summary.json",
            jq_schema = '.[]',
            text_content = False,
            json_lines = False,
            content_key = content_key,
            metadata_func = self.metadata_func
        )
        
        data = loader.load()
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        data = text_splitter.split_documents(data)
        return data
    
    def csv_data_loader(self):
        loader = CSVLoader(
            file_path = f"database/cord_19_covid_evidence.csv",
            source_column = "abstract",
            metadata_columns = ["cord_uid", "source_x", "doi", "pmcid", "pubmed_id", "publish_time", "title", "authors", "url"],
        )
        
        data = loader.load()
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        data = text_splitter.split_documents(data)
        return data
    
    @torch.inference_mode()
    def search_db(self, query, source, return_all = False):
        
        
        if len(self.evidence_db) < 1 and self.evidence_db == {}:
            print("Initialize Evidence Database Instance")
            self.evidence_db = self.prepare_database_runtime()
        
        
        
        if self.db_type == "faiss":
            docs = self.evidence_db[source].similarity_search(query, k = 20, fetch_k = 30)
            
            if return_all: return docs    
            return docs[0].page_content, docs[0].metadata["url"]
        
        elif self.db_type == "chroma":
            docs = self.evidence_db[source].similarity_search(query, k = 10)
            
            
            if return_all: return docs
            
            if "url" not in docs[0].metadata.keys(): url = ""
            else: url = docs[0].metadata["url"]
            return docs[0].page_content, url
    
    def create_faiss_db(self, source):
        if source == "litcovid":
            print("Create LITCOVID")
            data = self.data_loader(source = source, content_key = "abstract")
        elif source == "cord_19":
            data = self.csv_data_loader()
        else:
            data = self.data_loader(source = source)

        db = FAISS.from_documents(data, self.embeddings)
        db.save_local(self.faiss_evidence_dir.format(source = source))
    
    def create_chroma_db(self, source):
        if source == "litcovid":
            data = self.data_loader(source = source, content_key = "abstract")
        elif source == "cord_19":
            data = self.csv_data_loader()
        else:
            data = self.data_loader(source = source)
        
        data = chromautils.filter_complex_metadata(data)
        db = Chroma.from_documents(data, self.embeddings, persist_directory = self.chroma_evidence_dir.format(source = source))
    
    def build_evidence_database(self, db_type = None):
        if db_type == None:    
            if self.db_type == "faiss":
                for db_provider in self.evidence_database_providers:
                    self.create_faiss_db(source = db_provider)
            elif self.db_type == "chroma":
                for db_provider in self.evidence_database_providers:
                    self.create_chroma_db(source = db_provider)
        else:
            if db_type == "faiss":
                for db_provider in self.evidence_database_providers:
                    self.create_faiss_db(source = db_provider)
            elif db_type == "chroma":
                for db_provider in self.evidence_database_providers:
                    self.create_chroma_db(source = db_provider)
    
          
    def search_evidence(self, query, claim = "", context = ""):
        all_evidence = []
        ranked_evidences = []
        
        for i_evid, evid_src in enumerate(self.evidence_database_providers):
            evids = self.search_db(query = str(query), source = evid_src, return_all = True)
            
            if self.consider_entailment:
                d_entailed = []
                for d in evids:
                    entailment_status = self.entaiment_check(query = claim, evidence = d.page_content)
                    
                    if entailment_status["status"] == "entailment":
                        d_entailed.append({
                            "content": d.page_content, 
                            "url": d.metadata["url"], 
                            "status": entailment_status["status"],
                            "prob": entailment_status["prob"],
                            "entailment_prob": entailment_status["entailment_prob"],
                            "contradiction_prob": entailment_status["contradiction_prob"],
                            "neutral_prob": entailment_status["neutral_prob"],
                        })
                    elif entailment_status["entailment_prob"] > entailment_status["contradiction_prob"] and entailment_status["neutral_prob"] > entailment_status["contradiction_prob"] and entailment_status["neutral_prob"] > 0.8:
                        d_entailed.append({
                            "content": d.page_content, 
                            "url": d.metadata["url"], 
                            "prob": entailment_status["entailment_prob"],
                            "status": entailment_status["status"],
                            "entailment_prob": entailment_status["entailment_prob"],
                            "contradiction_prob": entailment_status["contradiction_prob"],
                            "neutral_prob": entailment_status["neutral_prob"],
                        })
                        
                d_entailed = sorted(d_entailed, key = lambda x: x["prob"], reverse = True)
            
            
                all_evidence.append({
                    "news_id": i_evid,
                    "source": evid_src,
                    "abstract": d_entailed[0]["content"] if len(d_entailed) > 0 else evids[0].page_content,
                    "url": d_entailed[0]["url"] if len(d_entailed) > 0 else evids[0].metadata["url"],
                    "prob": d_entailed[0]["entailment_prob"] if len(d_entailed) > 0 else 0.0,
                    "status": d_entailed[0]["status"] if len(d_entailed) > 0 else "none",
                    "entailment_prob": d_entailed[0]["entailment_prob"] if len(d_entailed) > 0 else 0.0,
                    "contradiction_prob": d_entailed[0]["contradiction_prob"] if len(d_entailed) > 0 else 0.0,
                    "neutral_prob": d_entailed[0]["neutral_prob"] if len(d_entailed) > 0 else 0.0,
                })

            else:
                all_evidence.append({
                    "news_id": i_evid,
                    "source": evid_src,
                    "abstract": evids[0].page_content,
                    "url": evids[0].metadata["url"],
                    "prob": 0.0,
                    "status": "none",
                    "entailment_prob": 0.0,
                    "contradiction_prob": 0.0,
                    "neutral_prob": 0.0,
                })
        
        
        
                
        query_embedding = self.local_search_embedder.encode(query, convert_to_tensor = True)
        
        evidences_only = [evid["abstract"] for evid in all_evidence]
        evidence_embedding = self.local_search_embedder.encode(evidences_only, convert_to_tensor = True)
        
        ranked_query_evidence_idx = stc_util.semantic_search(query_embedding, evidence_embedding, top_k = 10)
        
        for rank_ev in ranked_query_evidence_idx[0]:
            r_ev = all_evidence[rank_ev["corpus_id"]]
            ranked_evidences.append(r_ev)
            
        if claim != "" or context != "":
            print("with claim context")
            ranked_claim_evidences = []
        
            evidences_ranked_only = [evid["abstract"] for evid in ranked_evidences]
            evidence_ranked_embedding = self.local_search_embedder.encode(evidences_ranked_only, convert_to_tensor = True)
        
            claim_embedding = self.local_search_embedder.encode(f"{claim} {context}", convert_to_tensor = True)
            ranked_claim_evidence_idx = stc_util.semantic_search(claim_embedding, evidence_ranked_embedding, top_k = 10)

            for rank_ev in ranked_claim_evidence_idx[0]:
                r_ev = ranked_evidences[rank_ev["corpus_id"]]
                r_ev["sim_score"] = rank_ev["score"]
                ranked_claim_evidences.append(r_ev)
        
            ranked_evidences = ranked_claim_evidences
        
        return ranked_evidences
    
    def search_evidence_by_sources(self, query, sources, claim = "", context = ""):
        all_evidence = []
        ranked_evidences = []
        
        for i_evid, evid_src in enumerate(sources):
            evid, evid_url = self.search_db(query = str(query), source = evid_src)
            all_evidence.append({
                "news_id": i_evid,
                "source": evid_src,
                "abstract": evid,
                "url": evid_url,
            })
            
        query_embedding = self.local_search_embedder.encode(query, convert_to_tensor = True)
        
        evidences_only = [evid["abstract"] for evid in all_evidence]
        evidence_embedding = self.local_search_embedder.encode(evidences_only, convert_to_tensor = True)
        
        ranked_query_evidence_idx = stc_util.semantic_search(query_embedding, evidence_embedding, top_k = 5)
        
        for rank_ev in ranked_query_evidence_idx[0]:
            r_ev = all_evidence[rank_ev["corpus_id"]]
            ranked_evidences.append(r_ev)
        
        
        if claim != "" or context != "":
            print("with claim context")
            ranked_claim_evidences = []
        
            evidences_ranked_only = [evid["abstract"] for evid in ranked_evidences]
            evidence_ranked_embedding = self.local_search_embedder.encode(evidences_ranked_only, convert_to_tensor = True)
        
            claim_embedding = self.local_search_embedder.encode(f"{claim} {context}", convert_to_tensor = True)
            ranked_claim_evidence_idx = stc_util.semantic_search(claim_embedding, evidence_ranked_embedding, top_k = 5)
        
            for rank_ev in ranked_claim_evidence_idx[0]:
                r_ev = ranked_evidences[rank_ev["corpus_id"]]
                ranked_claim_evidences.append(r_ev)
        
            ranked_evidences = ranked_claim_evidences
                
        return ranked_evidences
    
    # def search_evidence_raw(self, query):
        
    # def search_evidence(self, query, claim, context):
    #     choosed_evidences, all_evidences = self.search_per_query(
    #         query = query, 
    #         claim = claim,
    #         context = context
    #     )
        
    #     return {
    #         "query": query,
    #         "evidence": choosed_evidences[0],
    #         "raw_evidences": all_evidences,
    #         "evidence_with_reference": choosed_evidences[0],
    #     }
        
if __name__ == "__main__":
    
    langchain = EvidenceRetrieval(mode = "build", test_dataset_type = "mm_covid19, recovery, mmcovar")
    # evidence = langchain.search_evidence(query = "blood clot")
    evidence = langchain.search_evidence(
        claim = "this week in virology pro vaccine pro science summary don t freak out about interest. 1. The experts are discussing the current situation with the new Omicron variant and emphasizing that it`s not time to panic. They are carefully analyzing the available data and cautioning against drawing premature conclusions.\n2. The panel is explaining the challenges of comparing the severity of the virus across different populations, like South Africa and the US, due to demographic differences. They are highlighting the importance of considering these factors when interpreting data.\n3. The experts are discussing the transmissibility of the new variant and explaining that displacement of the Delta variant doesn`t necessarily mean it`s more dangerous. They are emphasizing the need for more data to understand its impact.\n4. The panel is reiterating the importance of relying on scientific evidence and avoiding fear-based reactions to the new variant. They are advocating for a cautious and informed approach to the situation.",
        query = "What was the overall message of ``This Week in Virology`` regarding public reaction to the Omicron variant?",
    )
    
    print("EVIDENCE RETRIEVAL FINAL")
    pprint(evidence)
    
    # langchain.create_chroma_db(source = "nih")
    # langchain.create_faiss_db(source = "nih")
    
    # langchain.create_faiss_db(source = "cdc")
    # langchain.create_chroma_db(source = "cdc")
    
    # langchain.create_faiss_db(source = "litcovid")
    # langchain.create_chroma_db(source = "litcovid")
    
    # langchain.create_faiss_db(source = "politifact")
    # langchain.create_chroma_db(source = "politifact")
    
    # langchain.create_faiss_db(source = "recovery")
    # langchain.create_chroma_db(source = "recovery")
    
    # langchain.create_faiss_db(source = "mmcovar")
    # langchain.create_chroma_db(source = "mmcovar")
    
    # langchain.create_faiss_db(source = "mm-covid19_news")
    # langchain.create_chroma_db(source = "mm-covid19_news")
    