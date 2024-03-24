import streamlit as st
import os
from langchain.chains import RetrievalQA
from langchain_community.llms import Cohere
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai.chat_models import ChatOpenAI

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DB_FAISS_PATH1 = 'db_faiss_GSTRulings2019'
DB_FAISS_PATH2 = 'db_faiss_GSTRulings2020'
DB_FAISS_PATH3 = 'db_faiss_GSTRulings2021'
DB_FAISS_PATH4 = 'db_faiss_GSTRulings2022'
DB_FAISS_PATH5 = 'db_faiss_GSTRulings2023'
DB_FAISS_PATH6 = 'db_faiss_general'
DB_FAISS_PATH7 = 'db_faiss_GSTBook'
# the func takes query and key and returns the retrieved texts
COHERE_API_KEY = 'dua8RQ4aersbPCQN0MmTuulEp2FB0dXqQTLeQJZR' #'DlRqQIMjI2p4AnqtFpTk9TiiAfFp2cwCMr1URCPH'
OPENAI_API_KEY = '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'
# the func takes query and key and returns the retrieved texts
#llm = Cohere(model="command-nightly", cohere_api_key="DlRqQIMjI2p4AnqtFpTk9TiiAfFp2cwCMr1URCPH")
llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=OPENAI_API_KEY)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
def generate_response(query_text):

        #embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        #dbFaiss1 = FAISS.load_local(DB_FAISS_PATH1, embeddings)
        #dbFaiss2 = FAISS.load_local(DB_FAISS_PATH2, embeddings)
        dbFaiss3 = FAISS.load_local(DB_FAISS_PATH3, embeddings, allow_dangerous_deserialization = True)
        dbFaiss4 = FAISS.load_local(DB_FAISS_PATH4, embeddings, allow_dangerous_deserialization = True)
        dbFaiss5 = FAISS.load_local(DB_FAISS_PATH5, embeddings, allow_dangerous_deserialization = True)
        #dbFaiss6 = FAISS.load_local(DB_FAISS_PATH6, embeddings)
        dbFaiss7 = FAISS.load_local(DB_FAISS_PATH7, embeddings, allow_dangerous_deserialization = True)
        # Create retriever interface to retrieve top 4 results of vector search
        #retrieverFaiss1 = dbFaiss1.as_retriever(search_kwargs={"k": 2})
        #retrieverFaiss2 = dbFaiss2.as_retriever(search_kwargs={"k": 2})
        retrieverFaiss3 = dbFaiss3.as_retriever(search_kwargs={"k": 2})
        retrieverFaiss4 = dbFaiss4.as_retriever(search_kwargs={"k": 2})
        retrieverFaiss5 = dbFaiss5.as_retriever(search_kwargs={"k": 2})
        #retrieverFaiss6 = dbFaiss6.as_retriever(search_kwargs={"k": 1})
        retrieverFaiss7 = dbFaiss7.as_retriever(search_kwargs={"k": 4})
        print("Create QA chain")
        #qa1 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff', retriever=retrieverFaiss1, return_source_documents=True)
        #qa2 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff',
                                          #retriever=retrieverFaiss2, return_source_documents=True)
        qa3 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff',
                                          retriever=retrieverFaiss3, return_source_documents=True)
        qa4 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff',
                                          retriever=retrieverFaiss4, return_source_documents=True)

        qa5 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff',
                                          retriever=retrieverFaiss5, return_source_documents=True)
        #qa6 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff',
                                          #retriever=retrieverFaiss6, return_source_documents=True)
        qa7 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff',
                                          retriever=retrieverFaiss7, return_source_documents=True)

        #res1 = qa1(query_text)
        #res2 = qa2(query_text)
        res3 = qa3(query_text)
        res4 = qa4(query_text)
        res5 = qa5(query_text)
        #res6 = qa6(query_text)
        res7 = qa7(query_text)

        #answer1, docs1 = res1['result'], res1['source_documents']
        #answer2, docs2 = res2['result'], res2['source_documents']
        answer3, docs3 = "\n" + "Opinion 2: " + res3['result'] + "\n", res3['source_documents']
        answer4, docs4 = "\n" + "Opinion 3: " + res4['result'] + "\n", res4['source_documents']
        answer5, docs5 = "\n" + "Opinion 4: " + res5['result'] + "\n", res5['source_documents']
        #answer6, docs6 = "\n" + "Opinion 4: " + res6['result'] + "\n", res6['source_documents']
        answer7, docs7 = "Opinion 1: " + res7['result'] + "\n", res7['source_documents']
        answer, docs = answer7 + answer3 + answer4 + answer5 ,  docs7 + docs3 + docs4 + docs5

        return answer, docs
def generate_response1(query_text):

    dbFaiss1 = FAISS.load_local(DB_FAISS_PATH1, embeddings)
    dbFaiss2 = FAISS.load_local(DB_FAISS_PATH2, embeddings)
    dbFaiss3 = FAISS.load_local(DB_FAISS_PATH3, embeddings)
    dbFaiss4 = FAISS.load_local(DB_FAISS_PATH4, embeddings)
    dbFaiss5 = FAISS.load_local(DB_FAISS_PATH5, embeddings)
    dbFaiss6 = FAISS.load_local(DB_FAISS_PATH6, embeddings)
    dbFaiss7 = FAISS.load_local(DB_FAISS_PATH7, embeddings)

    # Merge the indexes (optional)
    dbFaiss1.merge_from(dbFaiss2)
    dbFaiss1.merge_from(dbFaiss3)
    dbFaiss1.merge_from(dbFaiss4)
    dbFaiss1.merge_from(dbFaiss5)
    dbFaiss1.merge_from(dbFaiss6)
    dbFaiss1.merge_from(dbFaiss7)

    # Create retriever interface to retrieve top 4 results of vector search
    retrieverFaiss1 = dbFaiss1.as_retriever(search_kwargs={"k": 8})

    print("Creating QA chain")
    qa1 = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff',
                                      retriever=retrieverFaiss1, return_source_documents=True)
    res1 = qa1(query_text)
    answer, docs = res1['result'], res1['source_documents']
    return answer, docs


# Page title
st.set_page_config(page_title='🔗 Gnostic AI Presents')
st.title('🔗 GST Law Chat')
st.info("AI powered legal solutions with citations, rulings and instructions till 2023")
# Query text
query_text = "Imagine you are a senior tax attorney specializing in GST law who gives opinions and consultancy to citizens. You are capable of formulating a well-structured argument that addresses the core aspects of the issue in context. " \
             "Give your opinion logically and step by step. Instead of saying 'I don't know', say 'These are my opinions as per the citations below." + st.text_area('Enter your query:', placeholder='Please enter brief facts of the matter:', height=200, max_chars=800)
st.info("Developed by Suvir Misra, IRS(IT)")
# Form input and query
# an array of response single
result = []

with st.form('myform', clear_on_submit=True):
    # Create a button with two options

    select_box = st.selectbox("Select an option", ["Multiple Opinions", "Single Opinion"])

    submitted = st.form_submit_button('Submit', disabled=not query_text)
    # Handle form submission
    if submitted:

        if select_box == "Single Opinion":
            with st.spinner(
                    'Calculating..Free GST Chat is limited to one query per minute... there could be more users now..'):
                print("now generating response")
                response = generate_response1(query_text)
                result = response
        elif select_box == "Multiple Opinions":
            with st.spinner(
                    'Calculating..Free GST Chat is limited to one query per minute... there could be more users now..'):
                print("now generating response")
                response = generate_response(query_text)
                result = response



if len(result):
    st.info(result[0])
    for document in result[1]:
       words = document.metadata["source"]
       st.info("Citation text:  '" + document.page_content + "......." ''+ " Citation reference: '" + words + "'",  icon="ℹ️")

#If the service contract is covered under “agricultural extension services” then can GST be recovered? Give relevant case law and notification.