import streamlit as st
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

DB_FAISS_PATH1 = 'db_faiss_GSTRulings2019'
DB_FAISS_PATH2 = 'db_faiss_GSTRulings2020'
# the func takes query and key and returns the retrieved texts
def generate_response(openai_api_key, query_text):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        #embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        dbFaiss1 = FAISS.load_local(DB_FAISS_PATH1, embeddings)
        dbFaiss2 = FAISS.load_local(DB_FAISS_PATH2, embeddings)
        # Create retriever interface to retrieve top 4 results of vector search
        retrieverFaiss1 = dbFaiss1.as_retriever(search_kwargs={"k": 2})
        retrieverFaiss2 = dbFaiss2.as_retriever(search_kwargs={"k": 2})
        print("Create QA chain")
        qa1 = RetrievalQA.from_chain_type(llm=OpenAI(openai_api_key=openai_api_key), chain_type='stuff', retriever=retrieverFaiss1, return_source_documents=True)
        qa2 = RetrievalQA.from_chain_type(llm=OpenAI(openai_api_key=openai_api_key), chain_type='stuff',
                                          retriever=retrieverFaiss2, return_source_documents=True)

        res1 =  qa1(query_text)
        res2 = qa2(query_text)
        answer1, docs1 = res1['result'], res1['source_documents']
        answer2, docs2 = res2['result'], res2['source_documents']
        answer, docs = answer1+answer2, docs1+docs2
        return  answer, docs

# Page title
st.set_page_config(page_title='🔗 Query Latest Ruling in Customs, Central Excise, Service Tax and GST:')
st.title('🔗 GST Law Chat')
st.info("Case Laws between 2019 to 2023")
# Query text
query_text = st.text_input('Enter your query:', placeholder = 'Please enter brief facts of the matter:')
st.info("Developed by Suvir Misra")
# Form input and query
# an array of response single
result = []

with st.form('myform', clear_on_submit=True):
    openai_api_key = st.text_input('OpenAI API Key', type='password', disabled=not (query_text))
    submitted = st.form_submit_button('Submit', disabled=not(query_text))
    if submitted and openai_api_key.startswith('sk-'):
        with st.spinner('Calculating...'):
            print("now generating response")
            response = generate_response(openai_api_key, query_text)
            result = response
            del openai_api_key

if len(result):
    st.info(result[0])
    for document in result[1]:
       words = document.metadata["source"]
       st.info("Citation text:  '" + document.page_content + "......." ''+ " Citation reference: '" + words + "'",  icon="ℹ️")

#If the service contract is covered under “agricultural extension services” then can GST be recovered? Give relevant case law and notification.