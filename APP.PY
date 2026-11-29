# visuals
st.title("Customer Clustering App")
st.write("Customer details")

# creating 2 columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customer Age")
    age = st.number_input("age", max_value=100, min_value=18, value=20)

with col2:
    st.subheader("Annual Income")
    annual_income = st.number_input(
        "annual_income", max_value=790000, min_value=10000, value=20000
    )

with col1:
    st.subheader("Spending Score")
    spending_score = st.number_input(
        "spending score", max_value=72, min_value=6, value=20
    )

# prediction button
if st.button("Predict"):
    predict = clustering(age, annual_income, spending_score)

    st.write("Predicted cluster:", predict)

    if predict == 0:
        st.write("Weekly")
    elif predict == 1:
        st.write("Promotion interested")
    else:
        st.write("Daily")
