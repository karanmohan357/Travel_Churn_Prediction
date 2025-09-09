import pandas as pd
import streamlit as st
import pickle

with open('travel_customer_churn.pkl','rb') as f:
    model=pickle.load(f)
with open('Scaler.pkl','rb') as f:
    scaler=pickle.load(f)

st.title("Travel Customer Churn Prediction")
st.write("Enter customer details:")

Age=st.number_input('Age',min_value=18,max_value=40,value=25)
FrequentFlyer=st.selectbox('Is Customer a Frequent Flyer',['Yes','No'])
AnnualIncomeClass=st.selectbox('Customers Annual Income Class',['Low','Middle','High'])
ServicesOptedFor=st.number_input('Number of Times Customer Opted Service',min_value=1,max_value=6,value=3)
AccountSyncedToSocialMedia=st.selectbox('Is Customers Account Synced To Social Media',['Yes','No'])
BookedHotelOrNot=st.selectbox('Did Customer Booked Hotel Or Not',['Yes','No'])

if st.button('Predict'):
    FrequentFlyer_num=1 if FrequentFlyer=='Yes' else 0
    AccountSyncedToSocialMedia_num=1 if AccountSyncedToSocialMedia=='Yes' else 0
    BookedHotelOrNot_num=1 if BookedHotelOrNot=='Yes' else 0
    mapping = {'High': 2, 'Middle': 1, 'Low': 0}
    AnnualIncomeClass_num = mapping.get(AnnualIncomeClass, 0)
    input_df=pd.DataFrame({
        'Age':Age,
        'FrequentFlyer':FrequentFlyer_num,
        'AnnualIncomeClass':AnnualIncomeClass_num,
        'ServicesOpted':ServicesOptedFor,
        'AccountSyncedToSocialMedia':AccountSyncedToSocialMedia_num,
        'BookedHotelOrNot':BookedHotelOrNot_num
    },index=[0])

    input_df_scaled=input_df.copy()
    input_df_scaled['Age']=scaler.transform(input_df_scaled[['Age']])

    prediction=model.predict(input_df_scaled)
    if prediction[0]==1:
        st.error('Customer is likely to churn')
    else:
        st.success('Customer is not likely to churn')
